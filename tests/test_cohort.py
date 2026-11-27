"""The fold function is shared by three papers' test sets, and the patient order feeds every pair term."""

import numpy as np
import pandas as pd

from stable_af import cohort


def test_folds_depend_only_on_patnr():
    a = np.array([5, 17, 123456, 9, 5])
    fold_a, val_a = cohort.assign_folds(a)
    fold_b, val_b = cohort.assign_folds(a[::-1])
    assert np.array_equal(fold_a, fold_b[::-1])
    assert np.array_equal(val_a, val_b[::-1])
    assert fold_a[0] == fold_a[4] and val_a[0] == val_a[4]


def test_fold_shares_are_7_1_2():
    patnr = np.arange(1, 200001)
    fold, val_u = cohort.assign_folds(patnr)
    assert set(np.unique(fold)) == set(range(cohort.N_FOLDS))
    for k in range(cohort.N_FOLDS):
        roles = cohort.fold_roles(fold, val_u, k)
        share = {r: float(np.mean(roles == r)) for r in ("train", "val", "test")}
        assert abs(share["test"] - 0.2) < 0.005
        assert abs(share["val"] - 0.1) < 0.005
        assert abs(share["train"] - 0.7) < 0.005
    tests = [set(patnr[cohort.fold_roles(fold, val_u, k) == "test"]) for k in range(cohort.N_FOLDS)]
    assert sum(len(t) for t in tests) == len(patnr)
    assert len(set().union(*tests)) == len(patnr)


def test_patient_order_and_pairs():
    t = pd.to_datetime(["2010-01-05 00:00", "2010-01-01 00:00", "2010-01-01 12:00", "2011-01-01 00:00", "2010-03-01 00:00"])
    df = pd.DataFrame({"row": np.arange(5), "PatNR": [1, 1, 1, 2, 1], "ecgID": [10, 11, 12, 13, 14],
                       "AcquisitionDateTime": t, "Age": 60, "Gender": 0, "Label": 0})
    out = cohort.add_patient_order(df)
    assert out["ecg_rank"].tolist() == [2, 0, 1, 0, 3]
    assert out["first_ecg"].tolist() == [False, True, False, True, False]
    assert np.isnan(out["gap_days"][1]) and np.isnan(out["gap_days"][3])
    assert np.isclose(out["gap_days"][2], 0.5) and np.isclose(out["gap_days"][0], 3.5)
    assert out["n_ecgs"].tolist() == [4, 4, 4, 1, 4]
    pairs = cohort.pair_counts(out, days=(1, 7, 90))
    assert pairs["1"] == {"pairs": 1, "patients": 1}
    assert pairs["7"]["pairs"] == 2 and pairs["90"]["pairs"] == 3
