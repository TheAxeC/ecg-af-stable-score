"""The comparison by sex: each group holds whole patients, by the sex of their first ECG, the all-patients group is the plain comparison, and the
level intervals and the table come out of it."""

import json

import numpy as np

from stable_af import compare_seeds, subgroups, tables
from stable_af.external import mimic_frame, ml4af_frame
from stable_af.mimic import mimic_index
from tests.test_external import _mimic_cohort, _ml4af_index, _write_runs


def _data(tmp):
    ml_index, cohort = _ml4af_index(), _mimic_cohort()
    ml_index["Gender"] = np.where(ml_index["PatNR"] % 2 == 0, 0, 1)
    ml_index.loc[(ml_index["PatNR"] == 0) & ~ml_index["first_ecg"], "Gender"] = 1  # sex recorded differently later
    cohort["gender"] = np.where(cohort["subject_id"] % 2 == 0, "M", "F")
    mi_index = mimic_index(cohort)
    a, b = ["m", "m_s1"], ["b", "b_s1"]
    for i, t in enumerate(a):
        _write_runs(tmp, ml_index, mi_index, t, 1.5, 10 + i)
    for i, t in enumerate(b):
        _write_runs(tmp, ml_index, mi_index, t, 1.0, 20 + i)
    return ml_index, cohort, mi_index, a, b


def test_groups_keep_whole_patients_and_all_is_the_plain_comparison(tmp_path):
    ml_index, cohort, mi_index, a, b = _data(tmp_path)
    out = subgroups.subgroups(ml_index, cohort, tmp_path / "data", a, b, boot=20, workers=1)
    for c in ("ml4af", "mimic"):
        assert out[c]["male"]["patients"] + out[c]["female"]["patients"] == out[c]["all"]["patients"] == 240
        pairs = lambda g: out[c][g]["pairs_within_days"]["7"]
        assert pairs("male") + pairs("female") == pairs("all")
    plain = compare_seeds.compare_frames([ml4af_frame(ml_index, tmp_path / "data" / t) for t in a],
                                         [ml4af_frame(ml_index, tmp_path / "data" / t) for t in b], 20,
                                         subgroups.SEEDS["ml4af"])
    for k in ("auroc", "auprc", "rho_7"):
        d, p = out["ml4af"]["all"]["differences"][k], plain["differences"][k]
        assert d["a"] == p["a"] and d["ci95"] == p["ci95"]
        assert d["a_ci95"][0] <= d["a_ci95"][1] and d["b_ci95"][0] <= d["b_ci95"][1]
    res = tmp_path / "results"
    (res / "subgroups").mkdir(parents=True)
    (res / "subgroups" / "subgroups.json").write_text(json.dumps(out))
    rows = tables.subgroup_rows(res)
    assert len(rows) == 18 and rows[0]["cohort"] == "ml4af"
