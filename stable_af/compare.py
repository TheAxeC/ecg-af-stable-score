"""Paired comparison of a trained model with the reference on the out-of-fold test predictions of all five folds.

Both models score every ECG of the cohort out of fold (stable_af.swing.out_of_fold), so every difference is
paired by ECG and patient. Differences are proposed minus reference.

    first-ECG AUROC   DeLong paired difference with its 95 percent interval
    first-ECG AUPRC   patient bootstrap, percentile 95 percent interval
    mean within-age AUROC, age-conditional reliability rho within 1, 7 and 30 days
                      the same patient bootstrap draws (a patient drawn k times counts k times, with all
                      its ECGs and pairs)

Non-inferiority on first-ECG AUROC and AUPRC and on mean within-age AUROC holds when the lower end of the
interval lies above minus the margin (0.01, 0.02 and 0.01).

The same bootstrap draws also give 95 percent intervals for the secondary measures of stable_af.swing, for each
model's level and for the difference: rho within 7 days per age band and per label, reliability over all ages
(1 - V / var without age bands) within 1, 7 and 30 days, the flag-flip rate within 1, 7 and 30 days at each
model's own threshold flagging the top 10 percent of first ECGs (fixed at its value on the whole cohort), and
the four variance shares of the scores of pairs within 7 days. Output is aggregates only:

    python -m stable_af.compare <index.parquet> <proposed_pred_dir> <reference_pred_dir> <out.json>
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from stable_af import swing

MARGINS = {"auroc": 0.01, "auprc": 0.02, "mean_within_age_auroc": 0.01}


def delong_paired(y, a, b):
    """AUROCs of scores a and b on labels y, their difference a - b and its DeLong standard error."""
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    aucs, v10, v01 = [], [], []
    for s in (a, b):
        r_all = rankdata(s)
        r_pos = rankdata(s[pos])
        r_neg = rankdata(s[neg])
        aucs.append((r_all[pos].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((r_all[pos] - r_pos) / n)
        v01.append(1.0 - (r_all[neg] - r_neg) / m)
    s10 = np.cov(np.vstack(v10))
    s01 = np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    return aucs[0], aucs[1], aucs[0] - aucs[1], float(np.sqrt(max(var, 0.0)))


def weighted_rho(pairs, w):
    """Age-conditional reliability of swing.reliability with pair weights w."""
    num = den = 0.0
    for band in np.unique(pairs["band"]):
        i = pairs["band"] == band
        wb, s0, s1 = w[i], pairs["s0"][i], pairs["s1"][i]
        nb = wb.sum()
        if nb == 0:
            continue
        v = float((wb * (s1 - s0) ** 2).sum() / nb / 2)
        mean = float((wb * (s0 + s1)).sum() / (2 * nb))
        var = float((wb * (s0 ** 2 + s1 ** 2)).sum() / (2 * nb) - mean ** 2)
        num, den = num + nb * v, den + nb * var
    return 1 - num / den if den else np.nan


def mean_within_age(first, score, w):
    out = []
    for band in np.unique(first["band"]):
        i = first["band"] == band
        if len(np.unique(first["y"][i][w[i] > 0])) == 2:
            out.append(roc_auc_score(first["y"][i], score[i], sample_weight=w[i]))
    return float(np.mean(out))


def pair_moments(s0, s1, w):
    """Weighted pair count, half mean squared difference V and variance of the pooled scores of a set of pairs."""
    nb = w.sum()
    if nb == 0:
        return 0.0, np.nan, np.nan
    v = float((w * (s1 - s0) ** 2).sum() / nb / 2)
    mean = float((w * (s0 + s1)).sum() / (2 * nb))
    var = float((w * (s0 ** 2 + s1 ** 2)).sum() / (2 * nb) - mean ** 2)
    return float(nb), v, var


def secondary(p7, pw, s7, sw, sfar, thr, w7, ww, wfar):
    """Secondary measures of one model under pair weights: p7 the pairs within 7 days, pw the pairs of each
    window, s7 and sw their scores, sfar the scores of the pairs more than a year apart, thr the model's flag
    threshold, w* the pair weights."""
    rec = {}
    for band in np.unique(p7["band"]):
        i = p7["band"] == band
        _, v, var = pair_moments(s7["s0"][i], s7["s1"][i], w7[i])
        rec[f"rho_7_band_{band}"] = 1 - v / var if var > 0 else np.nan
    for lab in (0, 1):
        i = p7["label"] == lab
        rec[f"rho_7_label_{lab}"] = weighted_rho({"band": p7["band"][i], "s0": s7["s0"][i], "s1": s7["s1"][i]}, w7[i])
    for wd in pw:
        s0, s1, w = sw[wd]["s0"], sw[wd]["s1"], ww[wd]
        _, v, var = pair_moments(s0, s1, w)
        rec[f"rho_all_ages_{wd}"] = 1 - v / var if var > 0 else np.nan
        rec[f"flip_{wd}"] = float((w * ((s0 >= thr) != (s1 >= thr))).sum() / w.sum())
    n = within_band = short = 0.0
    for band in np.unique(p7["band"]):
        i = p7["band"] == band
        nb, v, var = pair_moments(s7["s0"][i], s7["s1"][i], w7[i])
        if nb:
            n, within_band, short = n + nb, within_band + nb * var, short + nb * v
    within_band, short = within_band / n, short / n
    _, total = pair_moments(s7["s0"], s7["s1"], w7)[1:]
    growing = max(pair_moments(sfar["s0"], sfar["s1"], wfar)[1] - short, 0.0)
    split = {"age": total - within_band, "between_patients": within_band - short - growing,
             "within_growing": growing, "within_short": short}
    for k, v in split.items():
        rec[f"variance_share_{k}"] = v / total
    return rec


def measures(first, pairs, sa, sb, pa, pb, w_first, w_pairs):
    rec = {}
    for name, s_first, s_pairs in (("proposed", sa, pa), ("reference", sb, pb)):
        rec[name] = {"auprc": average_precision_score(first["y"], s_first, sample_weight=w_first),
                     "mean_within_age_auroc": mean_within_age(first, s_first, w_first)}
        for wd, p in pairs.items():
            rec[name][f"rho_{wd}"] = weighted_rho({**p, **s_pairs[wd]}, w_pairs[wd])
    return {k: rec["proposed"][k] - rec["reference"][k] for k in rec["proposed"]}, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("proposed")
    ap.add_argument("reference")
    ap.add_argument("out")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261115)
    args = ap.parse_args(argv)

    index = pd.read_parquet(args.index)
    dfa = swing.out_of_fold(index, args.proposed).sort_values("row").reset_index(drop=True)
    dfb = swing.out_of_fold(index, args.reference).sort_values("row").reset_index(drop=True)
    assert np.array_equal(dfa["row"].to_numpy(), dfb["row"].to_numpy())

    pat_codes, pat_of = np.unique(dfa["PatNR"].to_numpy(), return_inverse=True)
    n_pat = len(pat_codes)
    fm = dfa["first_ecg"].to_numpy()
    first = {"y": dfa["Label"].to_numpy()[fm], "band": dfa["band"].to_numpy()[fm], "pat": pat_of[fm]}
    sa, sb = dfa["score"].to_numpy()[fm], dfb["score"].to_numpy()[fm]

    auc_a, auc_b, d_auc, se = delong_paired(first["y"], sa, sb)
    z = norm.ppf(0.975)

    pa_all, pb_all = swing.consecutive_pairs(dfa), swing.consecutive_pairs(dfb)
    pairs, s_pa, s_pb = {}, {}, {}
    for wd in swing.WINDOWS:
        i = (pa_all["gap"] <= wd).to_numpy()
        pairs[wd] = {"band": pa_all["band"].to_numpy()[i], "pat": np.searchsorted(pat_codes, pa_all["PatNR"].to_numpy()[i])}
        s_pa[wd] = {"s0": pa_all["s0"].to_numpy()[i], "s1": pa_all["s1"].to_numpy()[i]}
        s_pb[wd] = {"s0": pb_all["s0"].to_numpy()[i], "s1": pb_all["s1"].to_numpy()[i]}

    i7 = (pa_all["gap"] <= 7).to_numpy()
    p7 = {**pairs[7], "label": pa_all["Label"].to_numpy()[i7]}
    ifar = (pa_all["gap"] > 365).to_numpy()
    far_pat = np.searchsorted(pat_codes, pa_all["PatNR"].to_numpy()[ifar])
    s_far = {name: {"s0": p_all["s0"].to_numpy()[ifar], "s1": p_all["s1"].to_numpy()[ifar]}
             for name, p_all in (("proposed", pa_all), ("reference", pb_all))}
    thr = {"proposed": float(np.quantile(sa, 1 - swing.FLAG_SHARE)),
           "reference": float(np.quantile(sb, 1 - swing.FLAG_SHARE))}
    s_win = {"proposed": s_pa, "reference": s_pb}

    def sec_both(w_pairs, w_far):
        return {name: secondary(p7, pairs, s_win[name][7], s_win[name], s_far[name], thr[name],
                                w_pairs[7], w_pairs, w_far) for name in ("proposed", "reference")}

    ones_pairs = {wd: np.ones(len(p["pat"])) for wd, p in pairs.items()}
    point, levels = measures(first, pairs, sa, sb, s_pa, s_pb, np.ones(len(sa)), ones_pairs)
    sec_point = sec_both(ones_pairs, np.ones(len(far_pat)))
    sec_boots = {name: {k: [] for k in sec_point[name]} for name in sec_point}

    rng = np.random.default_rng(args.seed)
    boots = {k: [] for k in point}
    for _ in range(args.boot):
        count = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat).astype(float)
        w_pairs = {wd: count[p["pat"]] for wd, p in pairs.items()}
        d, _ = measures(first, pairs, sa, sb, s_pa, s_pb, count[first["pat"]], w_pairs)
        for k, v in d.items():
            boots[k].append(v)
        for name, rec in sec_both(w_pairs, count[far_pat]).items():
            for k, v in rec.items():
                sec_boots[name][k].append(v)

    diff = {"auroc": {"proposed": float(auc_a), "reference": float(auc_b), "difference": float(d_auc),
                      "ci95": [float(d_auc - z * se), float(d_auc + z * se)], "method": "DeLong paired"}}
    for k, v in point.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        diff[k] = {"proposed": float(levels["proposed"][k]), "reference": float(levels["reference"][k]),
                   "difference": float(v), "ci95": [float(lo), float(hi)],
                   "method": f"patient bootstrap, {args.boot} draws"}
    noninf = {k: {"margin": m, "lower_ci": float(diff[k]["ci95"][0]), "met": bool(diff[k]["ci95"][0] > -m)}
              for k, m in MARGINS.items()}
    ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]
    sec = {}
    for k in sec_point["proposed"]:
        a, b = np.asarray(sec_boots["proposed"][k]), np.asarray(sec_boots["reference"][k])
        sec[k] = {"proposed": float(sec_point["proposed"][k]), "proposed_ci95": ci(a),
                  "reference": float(sec_point["reference"][k]), "reference_ci95": ci(b),
                  "difference": float(sec_point["proposed"][k] - sec_point["reference"][k]),
                  "difference_ci95": ci(a - b), "method": f"patient bootstrap, {args.boot} draws"}
    out = {"patients": int(n_pat), "first_ecgs": int(len(sa)),
           "pairs_within_days": {str(wd): int(len(p["pat"])) for wd, p in pairs.items()},
           "pairs_more_than_365_days": int(len(far_pat)), "flag_threshold_logit": thr,
           "differences": diff, "non_inferiority": noninf, "secondary": sec}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
