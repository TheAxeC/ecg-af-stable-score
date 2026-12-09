"""The external validation cohort on MIMIC-IV-ECG, defined like the ml4af cohort.

The ml4af cohort holds sinus-rhythm ECGs with a patient-level AF label; an AF patient's sinus ECGs from 31 days
before the first AF event onwards are included (Gruwez et al. 2023). The same definition on MIMIC-IV-ECG v1.0 and
MIMIC-IV v3.1:

- sinus rhythm: a machine report statement names sinus rhythm, sinus bradycardia, sinus tachycardia or sinus
  arrhythmia, and no statement names atrial fibrillation, atrial flutter or pacing;
- AF patient: an admission coded ICD-9 42731 or ICD-10 I48.0, I48.1*, I48.2* or I48.91, or an ECG whose report
  names atrial fibrillation; the first AF event is the earliest such admission time or ECG time;
- flutter-only patients (ICD-9 42732, ICD-10 I48.3, I48.4, I48.92 or a report naming atrial flutter, without AF)
  are left out, since they are neither AF nor AF-free;
- no-AF patient: at least one admission in MIMIC-IV with diagnosis codes and none of the codes above, so a patient
  seen only in the emergency department, whose AF status is not coded, is not counted as AF-free;
- an AF patient's sinus ECGs from 31 days before the first AF event onwards, a no-AF patient's sinus ECGs;
- age at the ECG from anchor_age and anchor_year, 18 or older.

Scoring: each ECG's 8 leads are converted to the ml4af sample unit at 4.88 microvolts per count (rounded, clipped to
int16) and scored by models trained on ml4af only, with no retraining, tuning or recalibration on MIMIC. A run's
score of an ECG is the mean AF logit of its five fold models; each fold model's own logit is kept beside it.

Run as a module (the cohort and scale commands read only the metadata and a sample of records):
    python -m stable_af.mimic cohort <mimic_ecg_dir> <mimic_iv_dir> <data_dir> <qa_dir>
    python -m stable_af.mimic scale <ml4af.parquet> <mimic_ecg_dir> <index.parquet> <qa_dir>
    python -m stable_af.mimic score <zip> <index.parquet> <models_dir> <pred_dir> <qa_dir> --tags <tag> [<tag> ...]
"""

import argparse
import json
import zipfile
from pathlib import Path

import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from stable_af.cohort import AGE_BANDS, LEADS, N_FOLDS, N_SAMPLES, PAIR_DAYS
from stable_af.model import AttiaNet, af_score
from stable_af.train_baseline import SAMPLE_SCALE, pick_device, use_bf16

ZIP_NAME = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"
ZIP_ROOT = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
# The 8 independent leads in the order of the ml4af cohort's Lead1 to Lead8 is taken to be I, II, V1 to V6; the
# scale command checks the polarity and amplitude of each lead against it.
MIMIC_LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
WINDOW_BEFORE_AF_DAYS = 31
# The ml4af sample unit in microvolts, fixed before any MIMIC result from the lead amplitude check (results/mimic/scale.json).
UV_PER_COUNT = 4.88
SINUS = ("sinus rhythm", "sinus bradycardia", "sinus tachycardia", "sinus arrhythmia")
NOT_SINUS = ("atrial fibrillation", "atrial flutter", "paced", "pacing", "pacemaker")
AF_ICD9 = {"42731"}
FLUTTER_ICD9 = {"42732"}
FLUTTER_ICD10 = ("I483", "I484", "I4892")


def af_code(code, version):
    code = str(code).replace(".", "").upper()
    if int(version) == 9:
        return code in AF_ICD9
    return code.startswith(("I480", "I481", "I482", "I4891"))


def flutter_code(code, version):
    code = str(code).replace(".", "").upper()
    if int(version) == 9:
        return code in FLUTTER_ICD9
    return code.startswith(FLUTTER_ICD10)


def report_text(mm):
    cols = [c for c in mm.columns if c.startswith("report_")]
    return mm[cols].fillna("").astype(str).agg(" | ".join, axis=1).str.lower()


def rhythm_flags(text):
    """Per ECG: sinus (a sinus statement and no AF, flutter or pacing statement), af, flutter."""
    has = lambda words: np.logical_or.reduce([text.str.contains(w, regex=False).to_numpy() for w in words])
    af = text.str.contains("atrial fibrillation", regex=False).to_numpy()
    flutter = text.str.contains("atrial flutter", regex=False).to_numpy()
    return has(SINUS) & ~has(NOT_SINUS), af, flutter


def build_cohort(ecg_dir, iv_dir):
    """The cohort index (one row per included ECG) and the counts at each step."""
    ecg_dir, iv_dir = Path(ecg_dir), Path(iv_dir)
    rec = pd.read_csv(ecg_dir / "record_list.csv", parse_dates=["ecg_time"])
    mm = pd.read_csv(ecg_dir / "machine_measurements.csv", low_memory=False)
    text = report_text(mm)
    sinus, af_ecg, flutter_ecg = rhythm_flags(text)
    flags = pd.DataFrame({"study_id": mm["study_id"], "sinus": sinus, "af_ecg": af_ecg, "flutter_ecg": flutter_ecg})
    df = rec.merge(flags, on="study_id", how="inner")
    steps = {"records": int(len(rec)), "records_with_report": int(len(df)), "subjects": int(rec["subject_id"].nunique())}

    dx = pd.read_csv(iv_dir / "hosp" / "diagnoses_icd.csv.gz", dtype={"icd_code": str})
    adm = pd.read_csv(iv_dir / "hosp" / "admissions.csv.gz", usecols=["hadm_id", "admittime"], parse_dates=["admittime"])
    dx["af"] = [af_code(c, v) for c, v in zip(dx["icd_code"], dx["icd_version"])]
    dx["flutter"] = [flutter_code(c, v) for c, v in zip(dx["icd_code"], dx["icd_version"])]
    coded = set(dx["subject_id"].unique())
    af_adm = dx.loc[dx["af"], ["subject_id", "hadm_id"]].drop_duplicates().merge(adm, on="hadm_id")
    first_af = pd.concat([af_adm.groupby("subject_id")["admittime"].min(),
                          df.loc[df["af_ecg"]].groupby("subject_id")["ecg_time"].min()], axis=1).min(axis=1)
    flutter_subj = set(dx.loc[dx["flutter"], "subject_id"]) | set(df.loc[df["flutter_ecg"], "subject_id"])
    af_subj = set(first_af.index)

    pat = pd.read_csv(iv_dir / "hosp" / "patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    df = df.merge(pat, on="subject_id", how="inner")
    df["age"] = df["anchor_age"] + (df["ecg_time"].dt.year - df["anchor_year"])
    df["label"] = df["subject_id"].isin(af_subj).astype(np.int8)
    flutter_only = df["subject_id"].isin(flutter_subj - af_subj)
    no_af_coded = (df["label"] == 0) & df["subject_id"].isin(coded)

    keep = df["sinus"].to_numpy().copy()
    steps["sinus_ecgs"] = int(keep.sum())
    keep &= ~flutter_only.to_numpy()
    steps["sinus_ecgs_without_flutter_only"] = int(keep.sum())
    keep &= ((df["label"] == 1) | no_af_coded).to_numpy()
    steps["sinus_ecgs_af_or_coded_no_af"] = int(keep.sum())
    t_af = df["subject_id"].map(first_af)
    in_window = (df["label"] == 0) | (df["ecg_time"] >= t_af - pd.Timedelta(days=WINDOW_BEFORE_AF_DAYS))
    keep &= in_window.to_numpy()
    steps["after_af_window"] = int(keep.sum())
    keep &= (df["age"] >= 18).to_numpy()
    steps["age_18_or_older"] = int(keep.sum())

    out = df.loc[keep, ["subject_id", "study_id", "path", "ecg_time", "age", "gender", "label"]].copy()
    out["first_af_time"] = out["subject_id"].map(first_af)
    out = out.sort_values(["subject_id", "ecg_time", "study_id"]).reset_index(drop=True)
    out["ecg_order"] = out.groupby("subject_id").cumcount()
    out["first_ecg"] = out["ecg_order"] == 0
    prev = out.groupby("subject_id")["ecg_time"].shift(1)
    out["days_since_prev"] = (out["ecg_time"] - prev).dt.total_seconds() / 86400.0
    return out, steps


def summary(idx, steps):
    first = idx[idx["first_ecg"]]
    per = idx.groupby("subject_id").size()
    gaps = idx["days_since_prev"].dropna()
    bands = []
    for lo, hi in AGE_BANDS:
        m = (first["age"] >= lo) & (first["age"] <= hi)
        bands.append({"band": f"{lo}-{hi}" if hi < 200 else f"{lo}+", "patients": int(m.sum()),
                      "label1_pct": round(100.0 * float(first.loc[m, "label"].mean()), 2) if m.any() else None})
    sex = [{"gender": g, "patients": int(len(x)), "label1_pct": round(100.0 * float(x["label"].mean()), 2)}
           for g, x in first.groupby("gender")]
    return {
        "steps": steps,
        "ecgs": int(len(idx)), "patients": int(len(first)),
        "label1_patients": int(first["label"].sum()), "first_ecg_prevalence": round(float(first["label"].mean()), 4),
        "ecgs_per_patient": {"mean": round(float(per.mean()), 2), "median": float(per.median()), "max": int(per.max()),
                             "share_more_than_one": round(float((per > 1).mean()), 4)},
        "consecutive_pairs_within_days": {str(d): int((gaps <= d).sum()) for d in PAIR_DAYS},
        "first_ecg_age_quartiles": [float(q) for q in first["age"].quantile([0.25, 0.5, 0.75])],
        "age_bands": bands, "sex": sex,
        "ecg_years": [int(idx["ecg_time"].dt.year.min()), int(idx["ecg_time"].dt.year.max())],
    }


def read_record(zf, path):
    """The 8 leads of one MIMIC-IV-ECG record in microvolts, float32 (8, 5000), and the raw gains."""
    base = f"{ZIP_ROOT}/{path}"
    hea = zf.read(base + ".hea").decode().splitlines()
    names, gains, baselines = [], [], []
    for line in hea[1:13]:
        f = line.split()
        g = f[2].split("/")[0]
        gain = float(g.split("(")[0])
        baseline = int(g.split("(")[1].rstrip(")")) if "(" in g else 0
        names.append(f[-1]); gains.append(gain); baselines.append(baseline)
    raw = np.frombuffer(zf.read(base + ".dat"), dtype="<i2").reshape(-1, len(names)).T
    sel = [names.index(n) for n in MIMIC_LEADS]
    uv = (raw[sel].astype(np.float32) - np.array(baselines)[sel, None]) / np.array(gains)[sel, None] * 1000.0
    return uv[:, :N_SAMPLES], [gains[i] for i in sel]


def to_counts(uv):
    """Microvolts (8, n) to the ml4af sample unit as int16 (8, N_SAMPLES): rounded, clipped, zero-padded if short.
    Returns the array, the number of clipped samples and whether the record was short."""
    c = np.rint(np.asarray(uv, dtype=np.float64) / UV_PER_COUNT)
    clipped = int(((c < -32768) | (c > 32767)).sum())
    c = np.clip(c, -32768, 32767).astype(np.int16)
    short = c.shape[1] < N_SAMPLES
    if short:
        c = np.pad(c, ((0, 0), (0, N_SAMPLES - c.shape[1])))
    return c[:, :N_SAMPLES], clipped, short


def mimic_index(cohort_index):
    """The cohort index in the columns the ml4af analysis code reads (row, PatNR, ecg_rank, gap_days, first_ecg,
    Label, Age), keeping the record path and the ECG and first AF times."""
    c = cohort_index
    return pd.DataFrame({"row": np.arange(len(c), dtype=np.int64), "PatNR": c["subject_id"].to_numpy(),
                         "ecg_rank": c["ecg_order"].to_numpy().astype(np.int32), "gap_days": c["days_since_prev"].to_numpy(),
                         "first_ecg": c["first_ecg"].to_numpy(), "Label": c["label"].to_numpy().astype(np.int64),
                         "Age": c["age"].to_numpy(), "path": c["path"].to_numpy(), "ecg_time": c["ecg_time"].to_numpy(),
                         "first_af_time": c["first_af_time"].to_numpy()})


class MimicRecords(Dataset):
    """The ECGs of a list of record paths inside the MIMIC-IV-ECG zip, in the ml4af sample unit."""

    def __init__(self, zip_path, paths):
        self.zip_path = str(zip_path)
        self.paths = list(paths)
        self._zf = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self._zf is None:  # opened per worker process
            self._zf = zipfile.ZipFile(self.zip_path)
        x, clipped, short = to_counts(read_record(self._zf, self.paths[i])[0])
        return torch.from_numpy(x), i, clipped, short


def load_fold_models(models_dir, tag, device):
    out = []
    for k in range(N_FOLDS):
        m = AttiaNet().to(device)
        m.load_state_dict(torch.load(Path(models_dir) / tag / f"fold{k}" / "model.pt", map_location=device))
        out.append(m.eval())
    return out


def score(zip_path, index, models_dir, tags, batch=512, workers=8):
    """The score of every ECG of index under each run in tags (the mean AF logit of its five fold models), read in
    one pass over the records. Returns a frame of row, one score column per tag and one column per tag and fold
    (<tag>_f<k>, the fold model's own AF logit), and the read counts."""
    device = pick_device()
    models = {t: load_fold_models(models_dir, t, device) for t in tags}
    dl = DataLoader(MimicRecords(zip_path, index["path"]), batch_size=batch, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda")
    out = {t: np.full(len(index), np.nan, dtype=np.float32) for t in tags}
    per_fold = {f"{t}_f{k}": np.full(len(index), np.nan, dtype=np.float32) for t in tags for k in range(N_FOLDS)}
    clipped = short = 0
    with torch.no_grad():
        for x, i, c, sh in dl:
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            i = i.numpy()
            clipped, short = clipped + int(c.sum()), short + int(sh.sum())
            for t, ms in models.items():
                logits = []
                for m in ms:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                        lg = m(x)
                    logits.append(af_score(lg.float()))
                logits = torch.stack(logits).cpu().numpy()
                out[t][i] = logits.mean(axis=0)
                for k in range(N_FOLDS):
                    per_fold[f"{t}_f{k}"][i] = logits[k]
    pred = pd.DataFrame({"row": index["row"].to_numpy(), **out, **per_fold})
    if pred[list(tags)].isna().any().any():
        raise RuntimeError("an ECG was not scored")
    return pred, {"ecgs": int(len(index)), "clipped_samples": clipped, "short_records": short, "device": str(device)}


def amplitude_stats(x):
    """Per lead, over ECGs: the median of the per-ECG maximum and minimum after removing the ECG's median."""
    c = x - np.median(x, axis=2, keepdims=True)
    return {"median_max": np.median(c.max(axis=2), axis=0).round(1).tolist(),
            "median_min": np.median(c.min(axis=2), axis=0).round(1).tolist(),
            "median_p99_minus_p1": np.median(np.percentile(c, 99, axis=2) - np.percentile(c, 1, axis=2), axis=0).round(1).tolist()}


def scale_check(ml4af_parquet, ecg_dir, index_path, n, seed=0):
    pf = pq.ParquetFile(ml4af_parquet)
    t = pf.read_row_group(0, columns=LEADS)
    t = t.slice(0, min(n, t.num_rows))
    m = np.stack([t.column(lead).combine_chunks().flatten().to_numpy().reshape(t.num_rows, N_SAMPLES)
                  for lead in LEADS], axis=1).astype(np.float32)
    idx = pd.read_parquet(index_path)
    rows = idx.sample(n=min(n, len(idx)), random_state=seed)
    with zipfile.ZipFile(Path(ecg_dir) / ZIP_NAME) as zf:
        recs = [read_record(zf, p) for p in rows["path"]]
    x = np.stack([r[0] for r in recs])
    return {"leads_ml4af": LEADS, "leads_mimic": MIMIC_LEADS, "n_ml4af": int(len(m)), "n_mimic": int(len(x)),
            "ml4af_sample_units": amplitude_stats(m), "mimic_microvolts": amplitude_stats(x),
            "mimic_gains_per_mV": sorted({g for r in recs for g in r[1]})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cohort", help="build the cohort index and its aggregate summary")
    c.add_argument("ecg_dir"); c.add_argument("iv_dir"); c.add_argument("data_dir"); c.add_argument("qa_dir")
    s = sub.add_parser("scale", help="compare the lead amplitudes of ml4af and MIMIC-IV-ECG")
    s.add_argument("ml4af"); s.add_argument("ecg_dir"); s.add_argument("index"); s.add_argument("qa_dir")
    s.add_argument("--n", type=int, default=2000)
    p = sub.add_parser("score", help="score every cohort ECG with models trained on ml4af")
    p.add_argument("zip"); p.add_argument("index"); p.add_argument("models_dir"); p.add_argument("pred_dir")
    p.add_argument("qa_dir")
    p.add_argument("--tags", nargs="+", required=True, help="run tags, each with fold0 to fold4 model.pt in models_dir")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-ecgs", type=int, default=0, help="score only this many ECGs (smoke test)")
    args = ap.parse_args(argv)
    qa = Path(args.qa_dir); qa.mkdir(parents=True, exist_ok=True)
    if args.cmd == "cohort":
        idx, steps = build_cohort(args.ecg_dir, args.iv_dir)
        Path(args.data_dir).mkdir(parents=True, exist_ok=True)
        idx.to_parquet(Path(args.data_dir) / "index.parquet", index=False)
        (qa / "cohort_summary.json").write_text(json.dumps(summary(idx, steps), indent=2) + "\n")
    elif args.cmd == "score":
        t0 = time.time()
        idx = mimic_index(pd.read_parquet(args.index))
        if args.max_ecgs:
            idx = idx.iloc[:args.max_ecgs]
        pred, counts = score(args.zip, idx, args.models_dir, args.tags, workers=args.workers)
        for t in args.tags:
            d = Path(args.pred_dir) / t
            d.mkdir(parents=True, exist_ok=True)
            cols = {t: "score", **{f"{t}_f{k}": f"score_f{k}" for k in range(N_FOLDS)}}
            pred[["row", *cols]].rename(columns=cols).to_parquet(d / "predictions.parquet", index=False)
        counts.update({"tags": list(args.tags), "uv_per_count": UV_PER_COUNT, "seconds": round(time.time() - t0, 1)})
        (qa / "score_summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    else:
        (qa / "scale.json").write_text(json.dumps(scale_check(args.ml4af, args.ecg_dir, args.index, args.n), indent=2) + "\n")
    print(f"[mimic] {args.cmd} done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
