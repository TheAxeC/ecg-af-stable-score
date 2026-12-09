"""The MIMIC-IV-ECG cohort keeps sinus ECGs and labels AF patients by code or report."""

import pandas as pd

from stable_af.mimic import af_code, flutter_code, rhythm_flags


def test_af_and_flutter_codes():
    assert af_code("42731", 9) and not af_code("42732", 9)
    assert af_code("I480", 10) and af_code("I4811", 10) and af_code("I4821", 10) and af_code("I4891", 10)
    assert not af_code("I483", 10) and not af_code("I4892", 10)
    assert flutter_code("42732", 9) and flutter_code("I483", 10) and flutter_code("I4892", 10)
    assert not flutter_code("I4891", 10)


def test_rhythm_flags():
    text = pd.Series(["sinus rhythm | borderline ecg", "atrial fibrillation | sinus rhythm", "sinus tachycardia",
                      "atrial flutter", "sinus rhythm | ventricular paced", "normal ecg"])
    sinus, af, flutter = rhythm_flags(text)
    assert sinus.tolist() == [True, False, True, False, False, False]
    assert af.tolist() == [False, True, False, False, False, False]
    assert flutter.tolist() == [False, False, False, True, False, False]


import io
import zipfile

import numpy as np
import torch

from stable_af import mimic
from stable_af.model import AttiaNet


def test_to_counts_uses_the_fixed_unit_and_clips():
    uv = np.zeros((8, mimic.N_SAMPLES))
    uv[0, 0], uv[1, 1], uv[2, 2] = 4.88, -48.8, 1e9
    c, clipped, short = mimic.to_counts(uv)
    assert c.dtype == np.int16 and c.shape == (8, mimic.N_SAMPLES)
    assert c[0, 0] == 1 and c[1, 1] == -10 and c[2, 2] == 32767 and clipped == 1 and not short
    c, _, short = mimic.to_counts(np.ones((8, 100)) * 4.88)
    assert short and c.shape == (8, mimic.N_SAMPLES) and c[0, 99] == 1 and c[0, 100] == 0


def _cohort():
    t = pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-01", "2021-05-01"])
    return pd.DataFrame({"subject_id": [1, 1, 2, 2], "study_id": [10, 11, 20, 21], "path": ["a", "b", "c", "d"],
                         "ecg_time": t, "age": [60, 60, 70, 71], "gender": ["M", "M", "F", "F"], "label": [1, 1, 0, 0],
                         "first_af_time": pd.to_datetime(["2020-01-02", "2020-01-02", None, None]),
                         "ecg_order": [0, 1, 0, 1], "first_ecg": [True, False, True, False],
                         "days_since_prev": [np.nan, 2.0, np.nan, 486.0]})


def test_mimic_index_has_the_ml4af_columns():
    idx = mimic.mimic_index(_cohort())
    assert idx["row"].tolist() == [0, 1, 2, 3] and idx["PatNR"].tolist() == [1, 1, 2, 2]
    assert idx["ecg_rank"].tolist() == [0, 1, 0, 1] and idx["gap_days"].iloc[1] == 2.0
    assert idx["Label"].tolist() == [1, 1, 0, 0] and idx["first_ecg"].tolist() == [True, False, True, False]


def _record_zip(path, uv_rows):
    """A zip holding WFDB records of 12 leads at gain 200 per mV, baseline 0; the 8 used leads carry uv_rows."""
    names = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
    with zipfile.ZipFile(path, "w") as zf:
        for rec, uv in uv_rows.items():
            raw = np.zeros((12, mimic.N_SAMPLES), dtype="<i2")
            for j, lead in enumerate(mimic.MIMIC_LEADS):
                raw[names.index(lead)] = np.rint(uv[j] * 200 / 1000).astype("<i2")
            hea = [f"{rec} 12 500 {mimic.N_SAMPLES}"] + [f"{rec}.dat 16 200.0(0)/mV 16 0 0 0 0 {n}" for n in names]
            zf.writestr(f"{mimic.ZIP_ROOT}/{rec}.hea", "\n".join(hea) + "\n")
            zf.writestr(f"{mimic.ZIP_ROOT}/{rec}.dat", raw.T.copy().tobytes())


def test_records_are_read_in_the_ml4af_unit(tmp_path):
    uv = np.zeros((8, mimic.N_SAMPLES)); uv[0, :] = 488.0; uv[7, :] = -976.0
    _record_zip(tmp_path / "r.zip", {"p1/r1": uv})
    x, i, clipped, short = mimic.MimicRecords(tmp_path / "r.zip", ["p1/r1"])[0]
    assert int(x[0, 0]) == 100 and int(x[7, 0]) == -200 and clipped == 0 and not short


def test_score_is_the_mean_logit_of_the_five_fold_models(tmp_path):
    rng = np.random.default_rng(0)
    uv = {f"p{k}/r": rng.normal(0, 300, (8, mimic.N_SAMPLES)) for k in range(3)}
    _record_zip(tmp_path / "r.zip", uv)
    torch.manual_seed(0)
    for k in range(5):
        (tmp_path / "m" / "t" / f"fold{k}").mkdir(parents=True)
        torch.save(AttiaNet().state_dict(), tmp_path / "m" / "t" / f"fold{k}" / "model.pt")
    idx = pd.DataFrame({"row": [0, 1, 2], "path": list(uv)})
    pred, counts = mimic.score(tmp_path / "r.zip", idx, tmp_path / "m", ["t"], batch=2, workers=0)
    ms = mimic.load_fold_models(tmp_path / "m", "t", torch.device("cpu"))
    x = torch.stack([mimic.MimicRecords(tmp_path / "r.zip", list(uv))[i][0] for i in range(3)]).float() / 1000.0
    with torch.no_grad():
        want = torch.stack([m(x)[:, 1] - m(x)[:, 0] for m in ms]).mean(dim=0).numpy()
    assert np.allclose(pred["t"].to_numpy(), want, atol=1e-4) and counts["ecgs"] == 3
    with torch.no_grad():
        f2 = (ms[2](x)[:, 1] - ms[2](x)[:, 0]).numpy()
    assert np.allclose(pred["t_f2"].to_numpy(), f2, atol=1e-4)
