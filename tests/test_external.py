"""The external validation analyses: the transfer drop, the first-pair flips and the near and far pairs."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stable_af import external, swing


def _frame(seed=0, n_pat=200, strength=1.0, noise=0.5):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        y = int(p % 4 == 0)
        t_af = pd.Timestamp("2020-01-01") if y else pd.NaT
        start = pd.Timestamp("2019-12-15") if p % 8 == 0 else pd.Timestamp("2021-06-01")
        for r in range(3):
            rows.append({"PatNR": p, "ecg_rank": r, "gap_days": np.nan if r == 0 else 2.0, "first_ecg": r == 0,
                         "Label": y, "Age": 30 + p % 60, "ecg_time": start + pd.Timedelta(days=2 * r),
                         "first_af_time": t_af})
    df = pd.DataFrame(rows)
    df["row"] = np.arange(len(df))
    df["score"] = strength * df["Label"] + rng.normal(0, noise, len(df))
    df["band"] = swing.band_labels(df["Age"].to_numpy())
    for k in range(5):
        df[f"score_f{k}"] = df["score"] + rng.normal(0, noise, len(df))
    return df


def test_identical_arms_differ_by_zero_in_every_analysis():
    ml, mi = _frame(0), _frame(1)
    tr = external.transfer([ml], [mi], [ml], [mi], boot=20, seed=0)
    assert tr["auroc_drop"]["difference"] == 0.0 and tr["auroc_drop"]["difference_ci95"] == [0.0, 0.0]
    thr = external.flag_threshold(ml)
    fl = external.first_flips([mi], [mi], [thr], [thr], boot=20, seed=0)
    assert fl["first_pair_flip"]["difference"] == 0.0 and fl["patients"] == 200
    nf = external.near_far([mi], [mi], boot=20, seed=0)
    assert nf["ratio_near_far"]["difference"] == 0.0 and nf["pairs"]["near"] == 50 and nf["pairs"]["far"] == 50


def test_drop_is_ml4af_minus_the_mimic_mean_over_fold_models():
    ml, weak = _frame(0, strength=2.0), _frame(1, strength=0.3)
    tr = external.transfer([ml], [weak], [ml], [weak], boot=10, seed=0)
    first_ml, first_mi = ml[ml["first_ecg"]], weak[weak["first_ecg"]]
    want = roc_auc_score(first_ml["Label"], first_ml["score"]) - np.mean(
        [roc_auc_score(first_mi["Label"], first_mi[f"score_f{k}"]) for k in range(5)])
    assert np.isclose(tr["auroc_drop"]["a"], want) and tr["auroc_drop"]["a"] > 0
    assert tr["auroc_drop"]["difference"] == 0.0 and tr["holds"]["auroc"] is False


def test_first_pair_flip_counts_crossings_of_the_threshold():
    df = _frame(0)
    df["score"] = 0.0
    df.loc[(df["ecg_rank"] == 1) & (df["PatNR"] < 50), "score"] = 1.0
    out = external.first_flips([df], [df], [0.5], [0.5], boot=5, seed=0)
    assert np.isclose(out["first_pair_flip"]["a"], 50 / 200)


def test_quieter_arm_has_smaller_near_and_far_swing():
    loud, quiet = _frame(1, noise=1.0), _frame(1, noise=0.2)
    out = external.near_far([quiet], [loud], boot=50, seed=0)
    assert out["v_near"]["difference"] < 0 and out["v_far"]["difference"] < 0


def _write_runs(tmp, ml_index, mi_index, tag, strength, seed):
    """ml4af out-of-fold predictions and MIMIC scores of one run, as the cluster writes them."""
    rng = np.random.default_rng(seed)
    pat = rng.normal(0, 1, ml_index["PatNR"].max() + 1)
    ml_score = strength * ml_index["Label"].to_numpy() + pat[ml_index["PatNR"].to_numpy()] + rng.normal(0, 0.5, len(ml_index))
    for k in range(5):
        d = tmp / "data" / tag / f"fold{k}"
        d.mkdir(parents=True)
        role = np.where(ml_index["PatNR"].to_numpy() % 5 == k, "test", "train")
        pd.DataFrame({"row": ml_index["row"], "score": ml_score.astype(np.float32), "role": role}).to_parquet(d / "predictions.parquet")
    pat = rng.normal(0, 1, mi_index["PatNR"].max() + 1)
    base = strength * mi_index["Label"].to_numpy() + pat[mi_index["PatNR"].to_numpy()]
    folds = {f"score_f{k}": base + rng.normal(0, 0.6, len(mi_index)) for k in range(5)}
    d = tmp / "data" / "mimic" / "pred" / tag
    d.mkdir(parents=True)
    pd.DataFrame({"row": mi_index["row"], "score": np.mean(list(folds.values()), axis=0), **folds}).to_parquet(
        d / "predictions.parquet")


def _ml4af_index(n_pat=240):
    rows = []
    for p in range(n_pat):
        for r in range(3):
            rows.append({"PatNR": p, "ecg_rank": r, "gap_days": np.nan if r == 0 else [0.5, 400.0][r - 1],
                         "first_ecg": r == 0, "Label": int(p % 4 == 0), "Age": 25 + p % 65})
    df = pd.DataFrame(rows)
    df["row"] = np.arange(len(df))
    return df


def _mimic_cohort(n_pat=240):
    rows = []
    for p in range(n_pat):
        y = int(p % 4 == 0)
        start = pd.Timestamp("2019-12-20") if p % 8 == 0 else pd.Timestamp("2021-06-01")
        for r in range(3):
            rows.append({"subject_id": 1000 + p, "study_id": p * 10 + r, "path": f"p{p}/r{r}",
                         "ecg_time": start + pd.Timedelta(days=[0.0, 0.5, 400.5][r]), "age": 25 + p % 65, "gender": "M",
                         "label": y, "first_af_time": pd.Timestamp("2020-01-01") if y else pd.NaT,
                         "ecg_order": r, "first_ecg": r == 0, "days_since_prev": [np.nan, 0.5, 400.0][r]})
    return pd.DataFrame(rows)


def test_external_end_to_end_into_the_table_and_the_figure(tmp_path):
    import json

    from stable_af import compare_seeds, figures, tables
    from stable_af.mimic import mimic_index

    ml_index, cohort_index = _ml4af_index(), _mimic_cohort()
    mi_index = mimic_index(cohort_index)
    a_tags, b_tags = ["m", "m_s1"], ["b", "b_s1"]
    for i, t in enumerate(a_tags):
        _write_runs(tmp_path, ml_index, mi_index, t, 1.5, 10 + i)
    for i, t in enumerate(b_tags):
        _write_runs(tmp_path, ml_index, mi_index, t, 1.0, 20 + i)
    out = external.external(ml_index, mi_index, tmp_path / "data", a_tags, b_tags, boot=20)
    assert out["hypothesis_3_first_pair_flips"]["mimic"]["patients"] == 240
    assert out["near_far_af_mimic"]["pairs"]["near"] == 30 and out["near_far_af_mimic"]["pairs"]["far"] == 30
    res = tmp_path / "results"
    (res / "mimic").mkdir(parents=True)
    (res / "mimic" / "external.json").write_text(json.dumps(out))
    (res / "compare_seeds").mkdir()
    ml = compare_seeds.compare(ml_index, [str(tmp_path / "data" / t) for t in a_tags],
                               [str(tmp_path / "data" / t) for t in b_tags], boot=10)
    (res / "compare_seeds" / "method_vs_baseline.json").write_text(json.dumps(ml))
    rows = tables.external_rows(res)
    assert len(rows) == 11 and rows[0]["measure"] == "MIMIC: rho within 7 days"
    (res / "figures").mkdir()
    figures.external(res, res / "figures")
    assert (res / "figures" / "external.png").stat().st_size > 10000
