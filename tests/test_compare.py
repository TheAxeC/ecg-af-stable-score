"""The paired comparison decides non-inferiority, so its AUROC difference and reliability must be right."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stable_af import swing
from stable_af.compare import delong_paired, secondary, weighted_rho


def test_delong_matches_sklearn_and_vanishes_for_identical_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.2).astype(int)
    a = y + rng.normal(size=400)
    b = 0.5 * y + rng.normal(size=400)
    auc_a, auc_b, d, se = delong_paired(y, a, b)
    assert np.isclose(auc_a, roc_auc_score(y, a)) and np.isclose(auc_b, roc_auc_score(y, b))
    assert np.isclose(d, auc_a - auc_b) and se > 0
    assert delong_paired(y, a, a)[2:] == (0.0, 0.0)


def test_delong_standard_error_agrees_with_a_bootstrap():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.3).astype(int)
    a = y + rng.normal(size=2000)
    b = a + 0.5 * rng.normal(size=2000)
    se = delong_paired(y, a, b)[3]
    diffs = []
    for _ in range(400):
        i = rng.integers(0, 2000, 2000)
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    assert abs(se / np.std(diffs) - 1) < 0.15


def test_unit_weights_give_the_reliability_of_swing():
    rng = np.random.default_rng(2)
    n = 300
    p = pd.DataFrame({"band": rng.choice(["18-49", "50-59", "80+"], n), "s0": rng.normal(size=n)})
    p["s1"] = p["s0"] + 0.5 * rng.normal(size=n)
    expect = swing.reliability(p)["rho_age_conditional"]
    got = weighted_rho({k: p[k].to_numpy() for k in ("band", "s0", "s1")}, np.ones(n))
    assert np.isclose(got, expect)
    # Weight 2 on every pair equals the pairs listed twice.
    d = pd.concat([p, p], ignore_index=True)
    assert np.isclose(weighted_rho({k: p[k].to_numpy() for k in ("band", "s0", "s1")}, np.full(n, 2.0)),
                      swing.reliability(d)["rho_age_conditional"])


def test_secondary_with_unit_weights_matches_swing():
    rng = np.random.default_rng(3)
    n = 600
    pairs = pd.DataFrame({"PatNR": np.arange(n), "gap": rng.choice([0.5, 3.0, 20.0, 400.0], n),
                          "Label": rng.integers(0, 2, n), "band": rng.choice(["18-49", "50-59", "80+"], n),
                          "s0": rng.normal(size=n)})
    pairs["s1"] = pairs["s0"] + 0.6 * rng.normal(size=n)
    first = pd.DataFrame({"first_ecg": True, "score": rng.normal(size=2000)})
    deck = swing.deck_aggregates(first, pairs)
    thr = float(np.quantile(first["score"], 1 - swing.FLAG_SHARE))
    arr = lambda m, cols: {c: pairs[c].to_numpy()[m] for c in cols}
    win = {wd: (pairs["gap"] <= wd).to_numpy() for wd in swing.WINDOWS}
    far = (pairs["gap"] > 365).to_numpy()
    p7 = {**arr(win[7], ["band"]), "label": pairs["Label"].to_numpy()[win[7]]}
    sw = {wd: arr(m, ["s0", "s1"]) for wd, m in win.items()}
    got = secondary(p7, win, sw[7], sw, arr(far, ["s0", "s1"]), thr, np.ones(win[7].sum()),
                    {wd: np.ones(m.sum()) for wd, m in win.items()}, np.ones(far.sum()))
    p = pairs[win[7]]
    rel = swing.reliability(p)
    for band, rec in rel["by_band"].items():
        assert np.isclose(got[f"rho_7_band_{band}"], rec["rho"])
    for lab in (0, 1):
        assert np.isclose(got[f"rho_7_label_{lab}"], swing.reliability(p[p["Label"] == lab])["rho_age_conditional"])
    for wd in swing.WINDOWS:
        assert np.isclose(got[f"rho_all_ages_{wd}"], deck["whole_cohort_rho_within_days"][str(wd)])
        assert np.isclose(got[f"flip_{wd}"], deck["flip_within_days"][str(wd)])
    for k, v in deck["variance_split"]["shares"].items():
        assert np.isclose(got[f"variance_share_{k}"], v)
