"""The comparison over seeds and patients: its levels, its point difference and what its interval covers."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stable_af import swing
from stable_af.compare_seeds import compare


def _index(n_pat=300, per=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        y = int(rng.uniform() < 0.3)
        age = float(rng.integers(20, 90))
        for r in range(per):
            rows.append({"PatNR": p, "ecg_rank": r, "gap_days": np.nan if r == 0 else float(rng.choice([0.5, 3.0, 20.0, 400.0])),
                         "first_ecg": r == 0, "Label": y, "Age": age})
    df = pd.DataFrame(rows)
    df["row"] = np.arange(len(df))
    return df


def _run(tmp, name, index, strength, noise_seed):
    rng = np.random.default_rng(noise_seed)
    pat_effect = rng.normal(0, 1, index["PatNR"].max() + 1)
    score = strength * index["Label"].to_numpy() + pat_effect[index["PatNR"].to_numpy()] + rng.normal(0, 0.5, len(index))
    d = tmp / name
    for k in range(5):
        (d / f"fold{k}").mkdir(parents=True)
        role = np.where(index["PatNR"].to_numpy() % 5 == k, "test", "train")
        pd.DataFrame({"row": index["row"], "score": score.astype(np.float32), "role": role}).to_parquet(
            d / f"fold{k}" / "predictions.parquet", index=False)
    return str(d)


def test_identical_arms_differ_by_zero(tmp_path):
    idx = _index()
    a = _run(tmp_path, "a", idx, 1.0, 1)
    out = compare(idx, [a], [a], boot=50)
    for k, d in out["differences"].items():
        assert d["difference"] == 0.0 and d["ci95"] == [0.0, 0.0]


def test_levels_of_one_run_match_swing(tmp_path):
    idx = _index()
    a = _run(tmp_path, "a", idx, 1.0, 1)
    b = _run(tmp_path, "b", idx, 0.5, 2)
    out = compare(idx, [a], [b], boot=20)
    df = swing.out_of_fold(idx, a)
    first = df[df["first_ecg"]]
    assert np.isclose(out["differences"]["auroc"]["a"], roc_auc_score(first["Label"], first["score"]))
    p = swing.consecutive_pairs(df)
    assert np.isclose(out["differences"]["rho_7"]["a"], swing.reliability(p[p["gap"] <= 7])["rho_age_conditional"])


def test_point_is_the_seed_mean_and_seed_variation_widens_the_interval(tmp_path):
    idx = _index(n_pat=600)
    seeds = [_run(tmp_path, f"a{s}", idx, st, 10 + s) for s, st in enumerate([0.2, 0.6, 1.0, 1.4, 1.8])]
    b = _run(tmp_path, "b", idx, 1.0, 99)
    many = compare(idx, seeds, [b], boot=300)
    d = many["differences"]["auroc"]
    assert np.isclose(d["a"], np.mean(d["a_per_seed"]))
    one = compare(idx, [seeds[2]], [b], boot=300)
    width = lambda x: x["differences"]["auroc"]["ci95"][1] - x["differences"]["auroc"]["ci95"][0]
    assert width(many) > 2 * width(one)


def test_noninferiority_verdicts_use_the_lower_end(tmp_path):
    idx = _index()
    a = _run(tmp_path, "a", idx, 1.0, 1)
    out = compare(idx, [a], [a], boot=20, noninferiority=True)
    assert all(v["met"] for v in out["non_inferiority"].values())


def test_secondary_of_identical_arms_differ_by_zero(tmp_path):
    idx = _index()
    a = _run(tmp_path, "a", idx, 1.0, 1)
    out = compare(idx, [a], [a], boot=10, with_secondary=True)
    assert "flip_7" in out["secondary"] and out["secondary"]["flip_7"]["difference"] == 0.0
