"""Score swing between repeat ECGs of a trained model, and the two primary measures, on out-of-fold test ECGs.

Each patient is a test patient in exactly one fold, so taking the test ECGs of every fold's predictions
gives one out-of-fold AF logit for every ECG of the cohort. Pairs are consecutive ECGs of one patient.

Measures (all on the AF logit s):
    V(dt)       half the mean squared pair difference, mean(d^2)/2 with d = s_t - s_t', per gap bin,
                age band and label: the within-patient variance at that interval
    flip rate   share of pairs whose two ECGs fall on different sides of the threshold that flags the
                top 10 percent of first-ECG scores
    rho_b       reliability on pairs within w days in age band b: 1 - V_b / var_b, var_b the variance of
                the pair ECGs' scores in that band; the age-conditional reliability is
                1 - sum_b n_b V_b / sum_b n_b var_b (n_b pairs in band b), so between-band age effects
                do not count as signal
    within-age AUROC  first-ECG AUROC inside each age band, and their unweighted mean

Output is aggregate counts and measures only:
    python -m stable_af.swing <index.parquet> <pred_dir> <out.json>
with <pred_dir>/fold<k>/predictions.parquet for k = 0..4. With --val-only it writes, for each fold present,
the validation measures of role_measures, which is what development runs are compared on.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from stable_af import cohort

GAP_BINS = [0.0, 1.0, 7.0, 30.0, 90.0, 365.0, np.inf]
WINDOWS = (1, 7, 30)
# The window of the reliability co-primary, in days.
PRIMARY_WINDOW = 7
FLAG_SHARE = 0.10


def band_labels(age):
    out = np.full(len(age), "", dtype=object)
    for lo, hi in cohort.AGE_BANDS:
        name = f"{lo}-{hi}" if hi < 200 else f"{lo}+"
        out[(age >= lo) & (age <= hi)] = name
    return out


def out_of_fold(index, pred_dir):
    parts = []
    for k in range(cohort.N_FOLDS):
        p = pd.read_parquet(Path(pred_dir) / f"fold{k}" / "predictions.parquet")
        parts.append(p[p["role"] == "test"][["row", "score"]])
    pred = pd.concat(parts, ignore_index=True)
    if pred["row"].duplicated().any():
        raise ValueError("an ECG is a test ECG in more than one fold")
    df = index.merge(pred, on="row", how="inner", validate="one_to_one")
    if len(df) != len(index):
        raise ValueError(f"{len(index) - len(df)} ECGs have no out-of-fold score")
    df["band"] = band_labels(df["Age"].to_numpy())
    return df


def consecutive_pairs(df):
    d = df.sort_values(["PatNR", "ecg_rank"], kind="mergesort").reset_index(drop=True)
    same = (d["PatNR"].to_numpy()[1:] == d["PatNR"].to_numpy()[:-1]) & \
           (d["ecg_rank"].to_numpy()[1:] == d["ecg_rank"].to_numpy()[:-1] + 1)
    later, earlier = d.iloc[1:][same].reset_index(drop=True), d.iloc[:-1][same].reset_index(drop=True)
    return pd.DataFrame({"PatNR": later["PatNR"], "gap": later["gap_days"], "Label": later["Label"],
                         "band": earlier["band"], "s0": earlier["score"].to_numpy(),
                         "s1": later["score"].to_numpy()})


def swing_stats(p, thr):
    d = p["s1"] - p["s0"]
    flip = (p["s0"] >= thr) != (p["s1"] >= thr)
    return {"pairs": int(len(p)), "patients": int(p["PatNR"].nunique()),
            "V": float(np.mean(d ** 2) / 2) if len(p) else None,
            "median_abs_diff": float(np.median(np.abs(d))) if len(p) else None,
            "flip_rate": float(np.mean(flip)) if len(p) else None}


def reliability(p):
    out, num, den = {}, 0.0, 0.0
    for band, g in p.groupby("band", sort=True):
        v = float(np.mean((g["s1"] - g["s0"]) ** 2) / 2)
        var = float(np.var(np.concatenate([g["s0"], g["s1"]])))
        out[band] = {"pairs": int(len(g)), "V": v, "var": var, "rho": 1 - v / var if var > 0 else None}
        num, den = num + len(g) * v, den + len(g) * var
    return {"rho_age_conditional": 1 - num / den if den else None, "by_band": out}


def discrimination(df):
    first = df[df["first_ecg"]]
    y, s = first["Label"].to_numpy(), first["score"].to_numpy()
    bands = {}
    for band, g in first.groupby("band", sort=True):
        if g["Label"].nunique() == 2:
            bands[band] = {"n": int(len(g)), "positives": int(g["Label"].sum()),
                           "auroc": float(roc_auc_score(g["Label"], g["score"]))}
    return {"first_ecg": {"n": int(len(y)), "positives": int(y.sum()), "auroc": float(roc_auc_score(y, s)),
                          "auprc": float(average_precision_score(y, s))},
            "within_age_auroc": bands,
            "mean_within_age_auroc": float(np.mean([b["auroc"] for b in bands.values()]))}


def summarise(df):
    first = df[df["first_ecg"]]
    thr = float(np.quantile(first["score"], 1 - FLAG_SHARE))
    pairs = consecutive_pairs(df)
    pairs["gap_bin"] = pd.cut(pairs["gap"], GAP_BINS, right=True, include_lowest=True).astype(str)
    swing = {}
    for gb, g in pairs.groupby("gap_bin", sort=False):
        rec = swing_stats(g, thr)
        rec["by_label"] = {str(int(lab)): swing_stats(h, thr) for lab, h in g.groupby("Label")}
        rec["by_band"] = {b: swing_stats(h, thr) for b, h in g.groupby("band", sort=True)}
        swing[gb] = rec
    rel = {}
    for w in WINDOWS:
        p = pairs[pairs["gap"] <= w]
        rel[str(w)] = reliability(p)
        rel[str(w)]["by_label"] = {str(int(lab)): reliability(h)["rho_age_conditional"] for lab, h in p.groupby("Label")}
    return {"ecgs": int(len(df)), "patients": int(df["PatNR"].nunique()), "pairs": int(len(pairs)),
            "flag_threshold": {"share_of_first_ecgs": FLAG_SHARE, "logit": thr},
            "score_sd_first_ecg": float(first["score"].std()),
            "discrimination": discrimination(df), "swing_by_gap_days": swing, "reliability_within_days": rel,
            "deck": {**deck_aggregates(df, pairs), "age_sex": age_sex_within_age(df)}}


def deck_aggregates(df, pairs, window=PRIMARY_WINDOW, grid=20, min_cell=10):
    """Aggregates the Direction 1 figures are drawn from.

    flip_within_days    flip rate at the top-10 percent threshold on all pairs within w days
    whole_cohort_rho    1 - V / var on pairs within w days, without age bands (age counts as signal)
    variance_split      shares of the variance of the scores of pairs within the window: between age bands,
                        between patients of one band, within patient growing with time (V beyond a year
                        minus V within the window, floored at 0) and within patient short-interval (V)
    pair_density        counts of pairs within the window on a grid x grid lattice of the two ECGs' first-ECG
                        percentiles (each model's own distribution, both orders of a pair); cells with fewer
                        than min_cell pairs are set to 0 so no cell describes a handful of patients
    """
    first = df[df["first_ecg"]]
    thr = float(np.quantile(first["score"], 1 - FLAG_SHARE))
    flips, whole = {}, {}
    for w in WINDOWS:
        p = pairs[pairs["gap"] <= w]
        if len(p) == 0:
            flips[str(w)] = whole[str(w)] = None
            continue
        flips[str(w)] = float(np.mean((p["s0"] >= thr) != (p["s1"] >= thr)))
        v = float(np.mean((p["s1"] - p["s0"]) ** 2) / 2)
        whole[str(w)] = 1 - v / float(np.var(np.concatenate([p["s0"], p["s1"]])))
    p = pairs[pairs["gap"] <= window]
    both = np.concatenate([p["s0"], p["s1"]])
    total = float(np.var(both))
    rel = reliability(p)
    n = sum(b["pairs"] for b in rel["by_band"].values())
    within_band = sum(b["pairs"] * b["var"] for b in rel["by_band"].values()) / n
    short = sum(b["pairs"] * b["V"] for b in rel["by_band"].values()) / n
    far = pairs[pairs["gap"] > 365]
    growing = max(float(np.mean((far["s1"] - far["s0"]) ** 2) / 2) - short, 0.0)
    split = {"age": total - within_band, "between_patients": within_band - short - growing,
             "within_growing": growing, "within_short": short}
    pct = lambda x: np.searchsorted(np.sort(first["score"].to_numpy()), x, side="right") / len(first)
    a, b = pct(p["s0"].to_numpy()), pct(p["s1"].to_numpy())
    edges = np.linspace(0, 1, grid + 1)
    h, _, _ = np.histogram2d(np.r_[a, b], np.r_[b, a], bins=[edges, edges])
    h[h < min_cell] = 0
    return {"flip_within_days": flips, "whole_cohort_rho_within_days": whole,
            "variance_split": {"window_days": window, "total": total,
                               "shares": {k: v / total for k, v in split.items()}},
            "pair_density": {"window_days": window, "grid": grid, "min_cell": min_cell,
                             "counts_both_orders": h.astype(int).tolist()}}


def age_sex_within_age(df):
    """Within-age AUROC of a logistic model on age and sex, fitted on the first ECGs of each fold's training
    patients and scored on that fold's test patients, pooled out of fold like the trained models."""
    from sklearn.linear_model import LogisticRegression
    first = df[df["first_ecg"]].copy()
    first["sex"] = pd.factorize(first["Gender"], sort=True)[0]
    x = first[["Age", "sex"]].to_numpy(dtype=float)
    first["oof"] = np.nan
    for k in range(cohort.N_FOLDS):
        roles = cohort.fold_roles(first["fold"].to_numpy(), first["val_u"].to_numpy(), k)
        tr, te = roles == "train", roles == "test"
        m = LogisticRegression().fit(x[tr], first["Label"].to_numpy()[tr])
        first.loc[te, "oof"] = m.decision_function(x[te])
    out = discrimination(first.assign(score=first["oof"]))
    return {"first_ecg": out["first_ecg"], "within_age_auroc": {b: v["auroc"] for b, v in out["within_age_auroc"].items()},
            "mean_within_age_auroc": out["mean_within_age_auroc"]}


def role_measures(df, window=PRIMARY_WINDOW):
    """The selection-time measures on one set of patients (all their ECGs scored): first-ECG AUROC and
    AUPRC, mean within-age AUROC and the age-conditional reliability on consecutive pairs within window days."""
    df = df.copy()
    df["band"] = band_labels(df["Age"].to_numpy())
    disc = discrimination(df)
    pairs = consecutive_pairs(df)
    rel = reliability(pairs[pairs["gap"] <= window])
    return {"auroc": disc["first_ecg"]["auroc"], "auprc": disc["first_ecg"]["auprc"],
            "mean_within_age_auroc": disc["mean_within_age_auroc"], "rho": rel["rho_age_conditional"],
            "rho_pairs": int(sum(b["pairs"] for b in rel["by_band"].values()))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("pred_dir")
    ap.add_argument("out")
    ap.add_argument("--val-only", action="store_true",
                    help="write the validation measures of each fold present in pred_dir instead of the test summary")
    args = ap.parse_args(argv)
    if args.val_only:
        index = pd.read_parquet(args.index)
        res = {}
        for k in range(cohort.N_FOLDS):
            f = Path(args.pred_dir) / f"fold{k}" / "predictions.parquet"
            if f.exists():
                p = pd.read_parquet(f)
                v = index.merge(p[p["role"] == "val"][["row", "score"]], on="row", how="inner", validate="one_to_one")
                res[f"fold{k}"] = role_measures(v)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res), flush=True)
        return 0
    res = summarise(out_of_fold(pd.read_parquet(args.index), args.pred_dir))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("ecgs", "pairs", "flag_threshold")}), flush=True)
    print(json.dumps(res["discrimination"]["first_ecg"]), flush=True)
    print(json.dumps({w: r["rho_age_conditional"] for w, r in res["reliability_within_days"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
