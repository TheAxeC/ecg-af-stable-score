"""Comparator arms of the stable score built from the predictions of trained runs, without training.

    average   inference averaging over a patient's ECGs: the score of an ECG is the mean AF logit of that ECG
              and every earlier ECG of the same patient (the score a clinic could compute at that visit); a
              patient's first ECG keeps its own score
    ensemble  the mean AF logit of several runs on the same folds

Each writes <out>/fold<k>/predictions.parquet (row, score, role) for k = 0..4, the format of the trainers, so
stable_af.swing and stable_af.compare read it; the files are patient-linked and stay in the cluster data folder.

    python -m stable_af.arms average <index.parquet> <pred_dir> <out>
    python -m stable_af.arms ensemble <out> <pred_dir> <pred_dir> ...
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stable_af import cohort


def causal_mean(df):
    """df with PatNR, ecg_rank and score; returns the running mean of score over each patient's ECGs up to each one."""
    d = df.sort_values(["PatNR", "ecg_rank"], kind="mergesort")
    g = d.groupby("PatNR", sort=False)["score"]
    run = g.cumsum() / (g.cumcount() + 1)
    return run.reindex(df.index)


def average(index, pred_dir, out):
    for k in range(cohort.N_FOLDS):
        p = pd.read_parquet(Path(pred_dir) / f"fold{k}" / "predictions.parquet")
        d = p.merge(index[["row", "PatNR", "ecg_rank"]], on="row", how="left", validate="one_to_one")
        # Val and test patients are disjoint, and all of a patient's ECGs share one role, so the mean stays in-role.
        d["score"] = causal_mean(d).astype(np.float32)
        (Path(out) / f"fold{k}").mkdir(parents=True, exist_ok=True)
        d[["row", "score", "role"]].to_parquet(Path(out) / f"fold{k}" / "predictions.parquet", index=False)


def ensemble(out, pred_dirs):
    for k in range(cohort.N_FOLDS):
        parts = [pd.read_parquet(Path(d) / f"fold{k}" / "predictions.parquet").sort_values("row").reset_index(drop=True)
                 for d in pred_dirs]
        for p in parts[1:]:
            if not (np.array_equal(p["row"].to_numpy(), parts[0]["row"].to_numpy())
                    and (p["role"].to_numpy() == parts[0]["role"].to_numpy()).all()):
                raise ValueError(f"fold {k}: the runs do not score the same ECGs in the same roles")
        e = parts[0][["row", "role"]].copy()
        e["score"] = np.mean([p["score"].to_numpy(dtype=np.float64) for p in parts], axis=0).astype(np.float32)
        (Path(out) / f"fold{k}").mkdir(parents=True, exist_ok=True)
        e[["row", "score", "role"]].to_parquet(Path(out) / f"fold{k}" / "predictions.parquet", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="arm", required=True)
    a = sub.add_parser("average")
    a.add_argument("index")
    a.add_argument("pred_dir")
    a.add_argument("out")
    e = sub.add_parser("ensemble")
    e.add_argument("out")
    e.add_argument("pred_dirs", nargs="+")
    args = ap.parse_args(argv)
    if args.arm == "average":
        average(pd.read_parquet(args.index), args.pred_dir, args.out)
    else:
        ensemble(args.out, args.pred_dirs)
    print(f"[arms] {args.arm} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
