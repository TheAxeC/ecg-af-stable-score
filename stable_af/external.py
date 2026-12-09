"""External validation on MIMIC-IV-ECG of the models trained on ml4af, by the design fixed in the project README
before any MIMIC result.

Arm A is the proposed objective and arm B standard training, each one run per training seed. On MIMIC a run's score
is the mean AF logit of its five fold models (stable_af.mimic score); on ml4af it is the out-of-fold test score. A
run's flag threshold is its ml4af one: the top 10 percent of its ml4af first ECGs. Every interval is the two-level
bootstrap of stable_af.compare_seeds: each draw resamples the patients of each cohort and, per arm, one training
seed, the same seed on both cohorts.

- Hypothesis 1: A's age-conditional reliability within 7 days on MIMIC is higher than B's (stable_af.compare_seeds
  on the MIMIC scores, with the secondary measures at the ml4af thresholds); first-ECG AUROC and AUPRC are tested
  for non-inferiority against B with the ml4af margins.
- Hypothesis 2: A loses less first-ECG AUROC and AUPRC from ml4af to MIMIC than B: the difference of the drops,
  A's minus B's, lies below 0. Both cohorts are scored by one model per ECG: on ml4af the out-of-fold model, on
  MIMIC each fold model alone, the MIMIC measure the mean over the five fold models.
- Hypothesis 3: at a patient's first ECG, the share of patients whose next ECG within 7 days falls on the other side
  of the flag threshold is lower for A, on ml4af and on MIMIC.
- Near and far (MIMIC, AF patients): on consecutive pairs within 7 days, half the mean squared score difference V for
  pairs whose earlier ECG lies within 31 days of the first AF event (near) and more than 365 days after it (far),
  and their ratio near over far, which does not depend on the score's scale.

Output is aggregates only:
    python -m stable_af.external <ml4af_index> <mimic_cohort_index> <data_dir> <out.json> --a <tag> ... --b <tag> ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from stable_af import swing
from stable_af.compare import MARGINS
from stable_af.compare_seeds import compare_frames
from stable_af.mimic import mimic_index

WINDOW = 7
NEAR_DAYS = 31
FAR_DAYS = 365
FOLD_SCORES = tuple(f"score_f{k}" for k in range(5))
TRANSFER_MARGINS = {k: MARGINS[k] for k in ("auroc", "auprc")}


def mimic_frame(index, pred_dir):
    """The MIMIC index (mimic.mimic_index) with one run's scores and age bands, sorted by row."""
    p = pd.read_parquet(Path(pred_dir) / "predictions.parquet")
    df = index.merge(p, on="row", how="inner", validate="one_to_one")
    if len(df) != len(index):
        raise ValueError(f"{len(index) - len(df)} MIMIC ECGs have no score")
    df["band"] = swing.band_labels(df["Age"].to_numpy())
    return df.sort_values("row").reset_index(drop=True)


def ml4af_frame(index, pred_dir):
    return swing.out_of_fold(index, pred_dir).sort_values("row").reset_index(drop=True)


def flag_threshold(df):
    return float(np.quantile(df.loc[df["first_ecg"], "score"], 1 - swing.FLAG_SHARE))


def patient_codes(df):
    return np.unique(df["PatNR"].to_numpy())


def bootstrap(stat, ra, rb, n_pat, boot, seed):
    """Two-level bootstrap over patients and training seeds. stat(run, counts) returns a dict of floats, counts
    holding each patient's draw count per cohort (one array per entry of n_pat); ra and rb are the runs of arms A
    and B. Returns, per key, the seed means of A and B, their difference and the 95 percent intervals."""
    rng = np.random.default_rng(seed)
    ones = tuple(np.ones(n) for n in n_pat)
    la, lb = [stat(r, ones) for r in ra], [stat(r, ones) for r in rb]
    keys = list(la[0])
    draws = {k: {"a": [], "b": [], "d": []} for k in keys}
    for _ in range(boot):
        counts = tuple(np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for n in n_pat)
        a, b = ra[rng.integers(len(ra))], rb[rng.integers(len(rb))]
        sa, sb = stat(a, counts), stat(b, counts)
        for k in keys:
            draws[k]["a"].append(sa[k]); draws[k]["b"].append(sb[k]); draws[k]["d"].append(sa[k] - sb[k])
    ci = lambda x: [float(v) for v in np.nanpercentile(np.asarray(x, dtype=float), [2.5, 97.5])]
    out = {}
    for k in keys:
        a, b = float(np.mean([r[k] for r in la])), float(np.mean([r[k] for r in lb]))
        out[k] = {"a": a, "a_ci95": ci(draws[k]["a"]), "b": b, "b_ci95": ci(draws[k]["b"]), "difference": a - b,
                  "difference_ci95": ci(draws[k]["d"]), "a_per_seed": [float(r[k]) for r in la],
                  "b_per_seed": [float(r[k]) for r in lb]}
    return out


def first_ecg_arrays(df, codes, cols=("score",)):
    f = df[df["first_ecg"]]
    return {"y": f["Label"].to_numpy(), "pat": np.searchsorted(codes, f["PatNR"].to_numpy()),
            "scores": [f[c].to_numpy() for c in cols]}


def transfer(ml_frames_a, mi_frames_a, ml_frames_b, mi_frames_b, boot, seed):
    """Hypothesis 2: the drop of first-ECG AUROC and AUPRC from ml4af to MIMIC, per arm and A minus B, each cohort
    scored by one model per ECG (on MIMIC each fold model alone, the measure averaged over the five)."""
    ml_codes, mi_codes = patient_codes(ml_frames_a[0]), patient_codes(mi_frames_a[0])
    run = lambda ml, mi: (first_ecg_arrays(ml, ml_codes), first_ecg_arrays(mi, mi_codes, FOLD_SCORES))

    def stat(r, counts):
        rec = {}
        for name, f, c in (("ml4af", r[0], counts[0]), ("mimic", r[1], counts[1])):
            w = c[f["pat"]]
            rec[f"auroc_{name}"] = float(np.mean([roc_auc_score(f["y"], x, sample_weight=w) for x in f["scores"]]))
            rec[f"auprc_{name}"] = float(np.mean([average_precision_score(f["y"], x, sample_weight=w) for x in f["scores"]]))
        for m in ("auroc", "auprc"):
            rec[f"{m}_drop"] = rec[f"{m}_ml4af"] - rec[f"{m}_mimic"]
        return rec

    ra = [run(a, b) for a, b in zip(ml_frames_a, mi_frames_a)]
    rb = [run(a, b) for a, b in zip(ml_frames_b, mi_frames_b)]
    out = bootstrap(stat, ra, rb, (len(ml_codes), len(mi_codes)), boot, seed)
    out["holds"] = {m: bool(out[f"{m}_drop"]["difference_ci95"][1] < 0) for m in ("auroc", "auprc")}
    return out


def first_pairs(df):
    """Patients whose second ECG lies within WINDOW days of the first: patient codes, first and second scores."""
    d = df.sort_values(["PatNR", "ecg_rank"], kind="mergesort")
    second = d[(d["ecg_rank"] == 1) & (d["gap_days"] <= WINDOW)].set_index("PatNR")["score"]
    first = d[d["ecg_rank"] == 0].set_index("PatNR")["score"]
    pats = second.index.to_numpy()
    return pats, first.loc[pats].to_numpy(), second.to_numpy()


def first_flips(frames_a, frames_b, thr_a, thr_b, boot, seed):
    """Hypothesis 3 on one cohort: the share of patients whose next ECG within 7 days falls on the other side of the
    flag threshold from their first ECG."""
    codes = patient_codes(frames_a[0])
    pats = first_pairs(frames_a[0])[0]
    pat = np.searchsorted(codes, pats)

    def run(df, thr):
        p, s0, s1 = first_pairs(df)
        if not np.array_equal(p, pats):
            raise ValueError("runs do not share the first pairs")
        return {"flip": (s0 >= thr) != (s1 >= thr)}

    def stat(r, counts):
        w = counts[0][pat]
        return {"first_pair_flip": float((w * r["flip"]).sum() / w.sum())}

    out = bootstrap(stat, [run(d, t) for d, t in zip(frames_a, thr_a)], [run(d, t) for d, t in zip(frames_b, thr_b)],
                    (len(codes),), boot, seed)
    out["patients"] = int(len(pats))
    out["holds"] = bool(out["first_pair_flip"]["difference_ci95"][1] < 0)
    return out


def near_far_pairs(df):
    """Consecutive pairs within WINDOW days of AF patients, split by the earlier ECG's time to the first AF event."""
    d = df.sort_values(["PatNR", "ecg_rank"], kind="mergesort").reset_index(drop=True)
    same = (d["PatNR"].to_numpy()[1:] == d["PatNR"].to_numpy()[:-1]) & \
           (d["ecg_rank"].to_numpy()[1:] == d["ecg_rank"].to_numpy()[:-1] + 1)
    later, earlier = d.iloc[1:][same].reset_index(drop=True), d.iloc[:-1][same].reset_index(drop=True)
    keep = ((later["gap_days"] <= WINDOW) & (earlier["Label"] == 1)).to_numpy()
    later, earlier = later[keep], earlier[keep]
    days = ((pd.to_datetime(earlier["ecg_time"]) - pd.to_datetime(earlier["first_af_time"])).dt.total_seconds()
            / 86400.0).to_numpy()
    near, far = np.abs(days) <= NEAR_DAYS, days > FAR_DAYS
    return earlier["PatNR"].to_numpy(), earlier["score"].to_numpy(), later["score"].to_numpy(), near, far


def near_far(frames_a, frames_b, boot, seed):
    codes = patient_codes(frames_a[0])
    pats, _, _, near, far = near_far_pairs(frames_a[0])
    pat = np.searchsorted(codes, pats)

    def run(df):
        p, s0, s1, n, f = near_far_pairs(df)
        if not (np.array_equal(p, pats) and np.array_equal(n, near) and np.array_equal(f, far)):
            raise ValueError("runs do not share the pairs")
        return {"sq": (s1 - s0) ** 2 / 2.0}

    def stat(r, counts):
        w = counts[0][pat]
        vn = float((w[near] * r["sq"][near]).sum() / w[near].sum())
        vf = float((w[far] * r["sq"][far]).sum() / w[far].sum())
        return {"v_near": vn, "v_far": vf, "ratio_near_far": vn / vf}

    out = bootstrap(stat, [run(d) for d in frames_a], [run(d) for d in frames_b], (len(codes),), boot, seed)
    out["pairs"] = {"near": int(near.sum()), "far": int(far.sum())}
    out["patients"] = {"near": int(len(np.unique(pats[near]))), "far": int(len(np.unique(pats[far])))}
    return out


def external(ml_index, mi_index, data_dir, a_tags, b_tags, boot=2000, seed=20261205):
    data_dir = Path(data_dir)
    ml_a = [ml4af_frame(ml_index, data_dir / t) for t in a_tags]
    ml_b = [ml4af_frame(ml_index, data_dir / t) for t in b_tags]
    mi_a = [mimic_frame(mi_index, data_dir / "mimic" / "pred" / t) for t in a_tags]
    mi_b = [mimic_frame(mi_index, data_dir / "mimic" / "pred" / t) for t in b_tags]
    thr_a, thr_b = [flag_threshold(d) for d in ml_a], [flag_threshold(d) for d in ml_b]
    h1 = compare_frames(mi_a, mi_b, boot, seed, noninferiority=True, with_secondary=True, thr_a=thr_a, thr_b=thr_b,
                        margins=TRANSFER_MARGINS)
    h1["holds"] = bool(h1["differences"]["rho_7"]["ci95"][0] > 0)
    return {"a_tags": list(a_tags), "b_tags": list(b_tags), "boot": boot,
            "ml4af_flag_thresholds": {"a": thr_a, "b": thr_b},
            "hypothesis_1_mimic": h1,
            "hypothesis_2_transfer": transfer(ml_a, mi_a, ml_b, mi_b, boot, seed + 1),
            "hypothesis_3_first_pair_flips": {"ml4af": first_flips(ml_a, ml_b, thr_a, thr_b, boot, seed + 2),
                                              "mimic": first_flips(mi_a, mi_b, thr_a, thr_b, boot, seed + 3)},
            "near_far_af_mimic": near_far(mi_a, mi_b, boot, seed + 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ml4af_index")
    ap.add_argument("mimic_index", help="the MIMIC cohort index written by stable_af.mimic cohort")
    ap.add_argument("data_dir", help="holds <tag>/fold<k>/predictions.parquet and mimic/pred/<tag>/predictions.parquet")
    ap.add_argument("out")
    ap.add_argument("--a", nargs="+", required=True, help="run tags of the proposed objective, one per seed")
    ap.add_argument("--b", nargs="+", required=True, help="run tags of standard training, one per seed")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    out = external(pd.read_parquet(args.ml4af_index), mimic_index(pd.read_parquet(args.mimic_index)), args.data_dir,
                   args.a, args.b, args.boot)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print("[external] rho_7 difference " + json.dumps(out["hypothesis_1_mimic"]["differences"]["rho_7"]["difference"]),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
