"""Calibration of a run's first-ECG AF probabilities, before and after recalibration on the validation patients.

For each fold, a logistic recalibration (Platt scaling: P(AF) = sigmoid(a s + b) on the AF logit s) is fitted on
the first ECGs of the fold's validation patients and applied to its test patients. Pooled over the five test
folds, for the raw probability sigmoid(s) and the recalibrated one: the Brier score, the expected calibration
error over ten equal-count bins, the calibration intercept (calibration in the large, the offset of a logistic
fit of the outcome on logit(p) with slope fixed at 1) and the calibration slope, and the mean predicted and the
observed AF share. A recalibration is affine in s, so AUROC and the reliability measures do not change.
Output is aggregates only:

    python -m stable_af.calibrate <index.parquet> <pred_dir> <out.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from stable_af import cohort


def ece(y, p, bins=10):
    order = np.argsort(p, kind="mergesort")
    parts = np.array_split(order, bins)
    return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in parts) / len(y))


def calibration_line(y, p):
    """Calibration intercept (logistic offset of y given logit(p), slope fixed at 1, by Newton's method) and slope
    (unpenalised logistic regression of y on logit(p))."""
    lp = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))
    slope = LogisticRegression(C=1e12, max_iter=1000).fit(lp[:, None], y).coef_[0, 0]
    c = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(lp + c)))
        step = (y - q).sum() / max((q * (1 - q)).sum(), 1e-12)
        c += step
        if abs(step) < 1e-10:
            break
    return float(c), float(slope)


def measures(y, p):
    intercept, slope = calibration_line(y, p)
    return {"brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p), "calibration_intercept": intercept,
            "calibration_slope": slope, "mean_predicted": float(p.mean()), "observed": float(y.mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("pred_dir")
    ap.add_argument("out")
    args = ap.parse_args(argv)
    index = pd.read_parquet(args.index)[["row", "Label", "first_ecg"]]
    ys, raw, cal, fits = [], [], [], {}
    for k in range(cohort.N_FOLDS):
        p = pd.read_parquet(Path(args.pred_dir) / f"fold{k}" / "predictions.parquet").merge(index, on="row")
        p = p[p["first_ecg"]]
        v, t = p[p["role"] == "val"], p[p["role"] == "test"]
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(v[["score"]].to_numpy(), v["Label"].to_numpy())
        fits[f"fold{k}"] = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]), "val_first_ecgs": int(len(v))}
        ys.append(t["Label"].to_numpy())
        raw.append(1 / (1 + np.exp(-t["score"].to_numpy(dtype=np.float64))))
        cal.append(lr.predict_proba(t[["score"]].to_numpy())[:, 1])
    y, raw, cal = np.concatenate(ys), np.concatenate(raw), np.concatenate(cal)
    out = {"test_first_ecgs": int(len(y)), "raw": measures(y, raw), "recalibrated": measures(y, cal), "fits": fits}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("raw", "recalibrated")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
