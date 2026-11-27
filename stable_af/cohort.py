"""Cohort index, patient folds and the signal array of the ml4af cohort.

The cohort is one parquet file with one row per ECG: PatNR, Gender, ecgID, AcquisitionDateTime, Age,
Lead1 to Lead8 (each a list of 5000 int32 samples, 10 s at 500 Hz) and the patient-level Label.

Three things are built from it:

- the index: one row per ECG in parquet row order, with the patient's ECG order, the first-ECG flag
  and the days since the patient's previous ECG;
- the folds: a fixed function of PatNR and FOLD_SEED, so every project that implements the same
  function tests on the same patients;
- the signal array: int16 of shape (n_ecgs, 8, 5000), row i holding parquet row i. It is rebuilt on
  each compute node's local disk from the parquet file, which is smaller than the array.

Run as a module:
    python -m stable_af.cohort index <parquet> <data_dir> <qa_dir>
    python -m stable_af.cohort summary <index.parquet> <parquet> <qa_dir>
    python -m stable_af.cohort signals <parquet> <out.npy>
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

LEADS = [f"Lead{i}" for i in range(1, 9)]
META = ["PatNR", "ecgID", "AcquisitionDateTime", "Age", "Gender", "Label"]
N_SAMPLES = 5000
N_FOLDS = 5
# Share of the patients outside the test fold that form the validation set: 0.125 of 80 percent is
# 10 percent of all patients, so each fold is a 7:1:2 train, validation and test split.
VAL_SHARE = 0.125
FOLD_SEED = 20261114
PAIR_DAYS = (1, 7, 30, 90)
# A sample at or beyond this magnitude is counted as near the int16 limit (a sign of saturation).
NEAR_LIMIT = 30000
AGE_BANDS = [(18, 49), (50, 59), (60, 69), (70, 79), (80, 200)]

_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _splitmix64(x):
    """SplitMix64 finaliser on a uint64 array (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return (z ^ (z >> np.uint64(31))) & _M64


def patient_uniform(patnr, seed=FOLD_SEED, stream=0):
    """A uniform number in [0, 1) per patient that depends only on PatNR, the seed and the stream."""
    p = np.asarray(patnr, dtype=np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        key = p * np.uint64(0x100000001B3) + np.uint64(seed) * np.uint64(0x9E3779B1) + np.uint64(stream)
    return (_splitmix64(key) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def assign_folds(patnr, seed=FOLD_SEED):
    """Return (test fold 0..4, validation draw in [0, 1)) per patient."""
    fold = np.floor(patient_uniform(patnr, seed, 0) * N_FOLDS).astype(np.int8)
    return fold, patient_uniform(patnr, seed, 1)


def fold_roles(fold, val_u, k):
    """Role of each row for test fold k: 'test', 'val' or 'train'."""
    fold = np.asarray(fold)
    val_u = np.asarray(val_u)
    roles = np.full(fold.shape, "train", dtype=object)
    roles[(fold != k) & (val_u < VAL_SHARE)] = "val"
    roles[fold == k] = "test"
    return roles


def read_meta(parquet):
    """Read the non-signal columns, one row per ECG in parquet row order."""
    table = pq.read_table(parquet, columns=META)
    df = table.to_pandas()
    df.insert(0, "row", np.arange(len(df), dtype=np.int64))
    return df


def add_patient_order(df):
    """Add each ECG's position in its patient's time order, the first-ECG flag and the gap in days."""
    order = df.sort_values(["PatNR", "AcquisitionDateTime", "ecgID"], kind="mergesort")
    grp = order.groupby("PatNR", sort=False)
    rank = grp.cumcount().to_numpy()
    gap = grp["AcquisitionDateTime"].diff().dt.total_seconds().to_numpy() / 86400.0
    n_ecgs = grp["row"].transform("size").to_numpy()
    out = df.copy()
    out.loc[order.index, "ecg_rank"] = rank
    out.loc[order.index, "gap_days"] = gap
    out.loc[order.index, "n_ecgs"] = n_ecgs
    out["ecg_rank"] = out["ecg_rank"].astype(np.int32)
    out["n_ecgs"] = out["n_ecgs"].astype(np.int32)
    out["first_ecg"] = out["ecg_rank"] == 0
    return out


def build_index(parquet, seed=FOLD_SEED):
    df = add_patient_order(read_meta(parquet))
    fold, val_u = assign_folds(df["PatNR"].to_numpy(), seed)
    df["fold"] = fold
    df["val_u"] = val_u
    return df


def pair_counts(df, days=PAIR_DAYS):
    """Consecutive same-patient ECG pairs with a gap of at most d days, and the patients holding them."""
    gap = df["gap_days"].to_numpy()
    out = {}
    for d in days:
        m = np.isfinite(gap) & (gap <= d)
        out[str(d)] = {"pairs": int(m.sum()), "patients": int(df.loc[m, "PatNR"].nunique())}
    return out


def quartiles(x):
    x = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"mean": round(float(x.mean()), 2), "sd": round(float(x.std(ddof=1)), 2), "median": float(med),
            "q1": float(q1), "q3": float(q3)}


def qa_summary(df, parquet):
    """Aggregate counts only; nothing per patient leaves the cluster's data folder."""
    patients = df.drop_duplicates("PatNR")
    labels_per_patient = df.groupby("PatNR")["Label"].nunique()
    first = df[df["first_ecg"]]
    folds = []
    for k in range(N_FOLDS):
        r = fold_roles(first["fold"].to_numpy(), first["val_u"].to_numpy(), k)
        row = {"fold": k}
        for role in ("train", "val", "test"):
            m = r == role
            row[f"{role}_patients"] = int(m.sum())
            row[f"{role}_label1_pct"] = round(100.0 * float(first["Label"].to_numpy()[m].mean()), 2)
            row[f"{role}_ecgs"] = int(df["PatNR"].isin(first["PatNR"].to_numpy()[m]).sum())
        folds.append(row)
    bands = []
    for lo, hi in AGE_BANDS:
        m = (first["Age"] >= lo) & (first["Age"] <= hi)
        bands.append({"band": f"{lo}-{hi}" if hi < 200 else f"{lo}+", "patients": int(m.sum()),
                      "label1_pct": round(100.0 * float(first.loc[m, "Label"].mean()), 2)})
    sex = []
    for value, g in first.groupby(first["Gender"].astype(str), sort=True):
        sex.append({"Gender": value, "patients": int(len(g)), "pct": round(100.0 * len(g) / len(first), 2),
                    "label1_pct": round(100.0 * float(g["Label"].mean()), 2)})
    return {
        "parquet": str(parquet),
        "fold_seed": FOLD_SEED,
        "ecgs": int(len(df)),
        "patients": int(len(patients)),
        "label1_patients": int(patients["Label"].sum()),
        "label1_ecgs": int(df["Label"].sum()),
        "first_ecg_prevalence": round(float(first["Label"].mean()), 4),
        "patients_with_both_labels": int((labels_per_patient > 1).sum()),
        "duplicate_ecgID": int(df["ecgID"].duplicated().sum()),
        "missing": {c: int(df[c].isna().sum()) for c in META},
        "date_range": [str(df["AcquisitionDateTime"].min()), str(df["AcquisitionDateTime"].max())],
        "age_range": [int(df["Age"].min()), int(df["Age"].max())],
        "patients_with_more_than_one_ecg_pct": round(100.0 * float((patients["n_ecgs"] > 1).mean()), 2),
        "consecutive_pairs": pair_counts(df),
        "first_ecg_age_bands": bands,
        "first_ecg_by_sex": sex,
        "first_ecg_age": quartiles(first["Age"]),
        "ecgs_per_patient": {**quartiles(patients["n_ecgs"]), "max": int(patients["n_ecgs"].max())},
        "folds": folds,
    }


def _convert_row_group(pf_path, rg, offset, out_path, n_rows):
    pf = pq.ParquetFile(pf_path)
    t = pf.read_row_group(rg, columns=LEADS)
    n = t.num_rows
    block = np.empty((n, len(LEADS), N_SAMPLES), dtype=np.int16)
    lo, hi = 0, 0
    at_min = np.zeros(n, dtype=bool)
    near = np.zeros((n, len(LEADS)), dtype=bool)
    for j, lead in enumerate(LEADS):
        col = t.column(lead).combine_chunks()
        lengths = pc.list_value_length(col).to_numpy(zero_copy_only=False)
        if col.null_count or not np.all(lengths == N_SAMPLES):
            raise ValueError(f"row group {rg} {lead}: {col.null_count} nulls, lengths "
                             f"{sorted(set(lengths.tolist()))[:5]} (expected {N_SAMPLES})")
        values = col.flatten().to_numpy().reshape(n, N_SAMPLES)
        lo, hi = min(lo, int(values.min())), max(hi, int(values.max()))
        if lo < -32768 or hi > 32767:
            raise ValueError(f"row group {rg} {lead}: sample range [{lo}, {hi}] does not fit int16")
        block[:, j, :] = values
        at_min |= (values == -32768).any(axis=1)
        near[:, j] = (np.abs(values) >= NEAR_LIMIT).any(axis=1)
    arr = np.load(out_path, mmap_mode="r+")
    assert arr.shape[0] == n_rows
    arr[offset:offset + n] = block
    arr.flush()
    del arr
    return rg, n, lo, hi, offset + np.flatnonzero(at_min), offset + np.flatnonzero(near.any(axis=1)), near.sum(axis=0)


def write_signals(parquet, out_path, workers=8):
    """Write the int16 signal array (n_ecgs, 8, 5000) in parquet row order; return the sample range."""
    pf = pq.ParquetFile(parquet)
    n_rows = pf.metadata.num_rows
    offsets = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows
                                               for i in range(pf.num_row_groups)])])
    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.int16, shape=(n_rows, len(LEADS), N_SAMPLES))
    del arr
    lo, hi, done = 0, 0, 0
    at_min_rows, near_rows, near_by_lead = [], [], np.zeros(len(LEADS), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_convert_row_group, parquet, rg, int(offsets[rg]), out_path, n_rows)
                for rg in range(pf.num_row_groups)]
        for f in futs:
            rg, n, a, b, r_min, r_near, by_lead = f.result()
            lo, hi, done = min(lo, a), max(hi, b), done + n
            at_min_rows.append(r_min)
            near_rows.append(r_near)
            near_by_lead += by_lead
    if done != n_rows:
        raise RuntimeError(f"wrote {done} rows, expected {n_rows}")
    near_rows = np.concatenate(near_rows)
    return {"rows": int(n_rows), "sample_min": lo, "sample_max": hi,
            "ecgs_with_sample_at_minus_32768": int(sum(len(r) for r in at_min_rows)),
            f"ecgs_with_abs_sample_ge_{NEAR_LIMIT}": int(len(near_rows)),
            f"leads_with_abs_sample_ge_{NEAR_LIMIT}": {lead: int(c) for lead, c in zip(LEADS, near_by_lead)},
            "near_limit_rows": near_rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="build the index with folds and the aggregate QA summary")
    a.add_argument("parquet")
    a.add_argument("data_dir", help="patient-level outputs; stays in the cluster data folder")
    a.add_argument("qa_dir", help="aggregate counts only")
    s = sub.add_parser("summary", help="write the aggregate QA summary again from an existing index")
    s.add_argument("index")
    s.add_argument("parquet", help="the cohort file the index was built from, recorded in the summary")
    s.add_argument("qa_dir", help="aggregate counts only")
    b = sub.add_parser("signals", help="build the int16 signal array")
    b.add_argument("parquet")
    b.add_argument("out")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--near-limit-rows", help="save the parquet rows with a sample near the int16 limit (.npy)")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.cmd == "index":
        df = build_index(args.parquet)
        Path(args.data_dir).mkdir(parents=True, exist_ok=True)
        Path(args.qa_dir).mkdir(parents=True, exist_ok=True)
        df.to_parquet(Path(args.data_dir) / "index.parquet", index=False)
        qa = qa_summary(df, args.parquet)
        qa["seconds"] = round(time.time() - t0, 1)
        (Path(args.qa_dir) / "cohort_summary.json").write_text(json.dumps(qa, indent=2) + "\n")
        print(json.dumps(qa, indent=2))
    elif args.cmd == "summary":
        qa = qa_summary(pd.read_parquet(args.index), args.parquet)
        qa["seconds"] = round(time.time() - t0, 1)
        Path(args.qa_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.qa_dir) / "cohort_summary.json").write_text(json.dumps(qa, indent=2) + "\n")
        print(json.dumps(qa, indent=2))
    else:
        info = write_signals(args.parquet, args.out, args.workers)
        rows = info.pop("near_limit_rows")
        if args.near_limit_rows:
            np.save(args.near_limit_rows, rows)
        info["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
