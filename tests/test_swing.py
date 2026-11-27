"""The swing and reliability numbers are the paper's primary measure (D); check them on a hand-sized case."""

import numpy as np
import pandas as pd

from stable_af import swing


def _pairs():
    # Two patients in band 50-59, one in 60-69; scores chosen so V and var are easy to state by hand.
    return pd.DataFrame({"PatNR": [1, 2, 3], "gap": [0.5, 3.0, 2.0], "Label": [0, 1, 0],
                         "band": ["50-59", "50-59", "60-69"],
                         "s0": [0.0, 2.0, 1.0], "s1": [1.0, 2.0, 3.0]})


def test_reliability_by_band_and_pooled():
    rel = swing.reliability(_pairs())
    b = rel["by_band"]["50-59"]
    assert np.isclose(b["V"], (1.0 + 0.0) / 2 / 2)
    assert np.isclose(b["var"], np.var([0.0, 2.0, 1.0, 2.0]))
    assert np.isclose(b["rho"], 1 - b["V"] / b["var"])
    c = rel["by_band"]["60-69"]
    assert np.isclose(c["V"], 2.0) and np.isclose(c["var"], 1.0)
    pooled = 1 - (2 * b["V"] + 1 * c["V"]) / (2 * b["var"] + 1 * c["var"])
    assert np.isclose(rel["rho_age_conditional"], pooled)


def test_consecutive_pairs_follow_patient_order():
    df = pd.DataFrame({"row": range(5), "PatNR": [7, 7, 7, 8, 9], "ecg_rank": [1, 0, 2, 0, 0],
                       "gap_days": [2.0, np.nan, 10.0, np.nan, np.nan], "Label": [1, 1, 1, 0, 0],
                       "band": ["60-69"] * 5, "score": [0.5, 0.1, 0.9, 0.0, 0.0]})
    p = swing.consecutive_pairs(df)
    assert len(p) == 2
    assert p["s0"].tolist() == [0.1, 0.5] and p["s1"].tolist() == [0.5, 0.9]
    assert p["gap"].tolist() == [2.0, 10.0]
    stats = swing.swing_stats(p, thr=0.6)
    assert np.isclose(stats["V"], (0.4 ** 2 + 0.4 ** 2) / 2 / 2)
    assert np.isclose(stats["flip_rate"], 0.5)


def test_deck_variance_shares_sum_to_one_and_small_cells_are_hidden():
    rng = np.random.default_rng(0)
    n = 400
    pat = np.repeat(np.arange(n), 2)
    latent = np.repeat(rng.normal(size=n), 2)
    df = pd.DataFrame({"PatNR": pat, "ecg_rank": np.tile([0, 1], n), "first_ecg": np.tile([True, False], n),
                       "gap_days": np.where(np.tile([0, 1], n) == 1, np.repeat(rng.choice([3.0, 500.0], n), 2), np.nan),
                       "Label": 0, "band": np.repeat(rng.choice(["50-59", "60-69"], n), 2),
                       "score": latent + 0.3 * rng.normal(size=2 * n)})
    pairs = swing.consecutive_pairs(df)
    out = swing.deck_aggregates(df, pairs, window=7, grid=4, min_cell=10)
    assert np.isclose(sum(out["variance_split"]["shares"].values()), 1.0)
    h = np.array(out["pair_density"]["counts_both_orders"])
    assert ((h == 0) | (h >= 10)).all() and np.allclose(h, h.T)
