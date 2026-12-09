"""Comparison of two arms over their training seeds and the patients, on the out-of-fold test predictions.

Each arm is one or more runs of the same setting with different training seeds, each scored out of fold on every
ECG of the cohort (stable_af.swing.out_of_fold). A measure's level for an arm is its mean over the arm's seeds, and
the difference is arm A's level minus arm B's. Each level's 95 percent interval and the difference's come from one
two-level bootstrap: each draw resamples the patients (a patient drawn k times counts k times, with all its ECGs
and pairs) and, for each arm independently, one of its seeds, so the interval covers the variation between training
runs as well as between patients. An arm with one run (an ensemble of seeds) contributes no seed variation.

Measures: first-ECG AUROC and AUPRC, mean within-age AUROC, the age-conditional reliability rho within 1, 7 and 30
days (stable_af.compare), and with --secondary the secondary measures of stable_af.compare.secondary, each seed at
its own flag threshold (the top 10 percent of its first ECGs). With --noninferiority the verdicts on first-ECG AUROC,
AUPRC and mean within-age AUROC use the margins of stable_af.compare. Output is aggregates only:

    python -m stable_af.compare_seeds <index.parquet> <out.json> --a <pred_dir> [<pred_dir> ...] --b <pred_dir> [...]
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from stable_af import swing
from stable_af.compare import MARGINS, mean_within_age, secondary, weighted_rho

PRIMARY = ("auroc", "auprc", "mean_within_age_auroc", "rho_1", "rho_7", "rho_30")


class Structure:
    """The first ECGs and the consecutive pairs of the cohort, with patient positions, shared by every run."""

    def __init__(self, df):
        self.rows = df["row"].to_numpy()
        self.pat_codes, pat_of = np.unique(df["PatNR"].to_numpy(), return_inverse=True)
        fm = df["first_ecg"].to_numpy()
        self.first_mask = fm
        self.first = {"y": df["Label"].to_numpy()[fm], "band": df["band"].to_numpy()[fm], "pat": pat_of[fm]}
        p = swing.consecutive_pairs(df)
        self.pairs = {}
        for wd in swing.WINDOWS:
            i = (p["gap"] <= wd).to_numpy()
            self.pairs[wd] = {"band": p["band"].to_numpy()[i], "pat": np.searchsorted(self.pat_codes, p["PatNR"].to_numpy()[i]),
                              "idx": i}
        i7 = (p["gap"] <= 7).to_numpy()
        self.p7 = {**self.pairs[7], "label": p["Label"].to_numpy()[i7]}
        self.far = (p["gap"] > 365).to_numpy()
        self.far_pat = np.searchsorted(self.pat_codes, p["PatNR"].to_numpy()[self.far])


class Run:
    """The scores of one run arranged on a Structure."""

    def __init__(self, df, st, thr=None):
        if not np.array_equal(df["row"].to_numpy(), st.rows):
            raise ValueError("runs do not score the same ECGs in the same order")
        self.first = df["score"].to_numpy()[st.first_mask]
        p = swing.consecutive_pairs(df)
        self.pairs = {wd: {"s0": p["s0"].to_numpy()[q["idx"]], "s1": p["s1"].to_numpy()[q["idx"]]} for wd, q in st.pairs.items()}
        self.far = {"s0": p["s0"].to_numpy()[st.far], "s1": p["s1"].to_numpy()[st.far]}
        self.thr = float(np.quantile(self.first, 1 - swing.FLAG_SHARE)) if thr is None else float(thr)


def levels(st, run, w_first, w_pairs):
    rec = {"auroc": roc_auc_score(st.first["y"], run.first, sample_weight=w_first),
           "auprc": average_precision_score(st.first["y"], run.first, sample_weight=w_first),
           "mean_within_age_auroc": mean_within_age(st.first, run.first, w_first)}
    for wd, q in st.pairs.items():
        rec[f"rho_{wd}"] = weighted_rho({"band": q["band"], **run.pairs[wd]}, w_pairs[wd])
    return rec


def sec_levels(st, run, w_pairs, w_far):
    return secondary(st.p7, st.pairs, run.pairs[7], run.pairs, run.far, run.thr, w_pairs[7], w_pairs, w_far)


def load(index, dirs):
    dfs = [swing.out_of_fold(index, d).sort_values("row").reset_index(drop=True) for d in dirs]
    return dfs


def compare(index, a_dirs, b_dirs, boot=2000, seed=20261204, noninferiority=False, with_secondary=False):
    return compare_frames(load(index, a_dirs), load(index, b_dirs), boot, seed, noninferiority, with_secondary)


def compare_frames(dfa, dfb, boot=2000, seed=20261204, noninferiority=False, with_secondary=False, thr_a=None,
                   thr_b=None, margins=MARGINS):
    """compare() on scored frames, one per run, each sorted by row with the columns of swing.out_of_fold. thr_a and
    thr_b give each run's flag threshold for the secondary measures (default: the run's own top 10 percent of first
    ECGs); margins the non-inferiority margins of the measures to test."""
    st = Structure(dfa[0])
    ra = [Run(d, st, None if thr_a is None else thr_a[i]) for i, d in enumerate(dfa)]
    rb = [Run(d, st, None if thr_b is None else thr_b[i]) for i, d in enumerate(dfb)]
    n_pat = len(st.pat_codes)
    ones_first = np.ones(len(st.first["y"]))
    ones_pairs = {wd: np.ones(len(q["pat"])) for wd, q in st.pairs.items()}
    ones_far = np.ones(len(st.far_pat))
    per_a = [levels(st, r, ones_first, ones_pairs) for r in ra]
    per_b = [levels(st, r, ones_first, ones_pairs) for r in rb]
    mean = lambda recs, k: float(np.mean([r[k] for r in recs]))
    sec_a = [sec_levels(st, r, ones_pairs, ones_far) for r in ra] if with_secondary else []
    sec_b = [sec_levels(st, r, ones_pairs, ones_far) for r in rb] if with_secondary else []

    rng = np.random.default_rng(seed)
    draws = {k: [] for k in PRIMARY}
    level_draws = {"a": {k: [] for k in PRIMARY}, "b": {k: [] for k in PRIMARY}}
    sec_draws = {"a": {}, "b": {}, "d": {}}
    for _ in range(boot):
        count = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat).astype(float)
        w_first = count[st.first["pat"]]
        w_pairs = {wd: count[q["pat"]] for wd, q in st.pairs.items()}
        a, b = ra[rng.integers(len(ra))], rb[rng.integers(len(rb))]
        la, lb = levels(st, a, w_first, w_pairs), levels(st, b, w_first, w_pairs)
        for k in PRIMARY:
            draws[k].append(la[k] - lb[k])
            level_draws["a"][k].append(la[k])
            level_draws["b"][k].append(lb[k])
        if with_secondary:
            w_far = count[st.far_pat]
            sa, sb = sec_levels(st, a, w_pairs, w_far), sec_levels(st, b, w_pairs, w_far)
            for k in sa:
                sec_draws["a"].setdefault(k, []).append(sa[k])
                sec_draws["b"].setdefault(k, []).append(sb[k])
                sec_draws["d"].setdefault(k, []).append(sa[k] - sb[k])

    ci = lambda x: [float(v) for v in np.nanpercentile(np.asarray(x, dtype=float), [2.5, 97.5])]
    method = f"bootstrap over patients and training seeds, {boot} draws"
    diff = {}
    for k in PRIMARY:
        diff[k] = {"a": mean(per_a, k), "a_ci95": ci(level_draws["a"][k]), "b": mean(per_b, k),
                   "b_ci95": ci(level_draws["b"][k]), "difference": mean(per_a, k) - mean(per_b, k),
                   "ci95": ci(draws[k]), "a_per_seed": [float(r[k]) for r in per_a],
                   "b_per_seed": [float(r[k]) for r in per_b], "method": method}
    out = {"a_runs": len(ra), "b_runs": len(rb), "patients": int(n_pat), "first_ecgs": int(len(st.first["y"])),
           "pairs_within_days": {str(wd): int(len(q["pat"])) for wd, q in st.pairs.items()}, "differences": diff}
    if noninferiority:
        out["non_inferiority"] = {k: {"margin": m, "lower_ci": diff[k]["ci95"][0], "met": bool(diff[k]["ci95"][0] > -m)}
                                  for k, m in margins.items()}
    if with_secondary:
        out["secondary"] = {k: {"a": mean(sec_a, k), "a_ci95": ci(sec_draws["a"][k]), "b": mean(sec_b, k),
                                "b_ci95": ci(sec_draws["b"][k]), "difference": mean(sec_a, k) - mean(sec_b, k),
                                "difference_ci95": ci(sec_draws["d"][k]), "method": method} for k in sec_a[0]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--a", nargs="+", required=True, help="prediction folders of arm A, one per training seed")
    ap.add_argument("--b", nargs="+", required=True, help="prediction folders of arm B, one per training seed")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--noninferiority", action="store_true")
    ap.add_argument("--secondary", action="store_true")
    args = ap.parse_args(argv)
    out = compare(pd.read_parquet(args.index), args.a, args.b, args.boot, args.seed, args.noninferiority, args.secondary)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v["difference"] for k, v in out["differences"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
