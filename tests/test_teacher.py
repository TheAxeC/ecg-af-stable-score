"""The teacher pools each patient's own ECGs only, and its sampler keeps a patient's ECGs together."""

import numpy as np
import pandas as pd
import torch

from stable_af.model import PatientTeacher
from stable_af.train_teacher import PatientSeries, series_slots


def test_a_patients_logit_ignores_the_other_patients_and_the_order_of_its_ecgs():
    torch.manual_seed(0)
    m = PatientTeacher().eval()
    x = torch.randn(5, 8, 5000)
    with torch.no_grad():
        both = m(x, torch.tensor([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]]), 2, 3)
        alone = m(x[3:], torch.tensor([[0, 0], [0, 1]]), 1, 2)
        swapped = m(x[[2, 0, 1]], torch.tensor([[0, 0], [0, 1], [0, 2]]), 1, 3)
    assert torch.allclose(both[1], alone[0], atol=1e-5)
    assert torch.allclose(both[0], swapped[0], atol=1e-5)


def test_series_sampler_caps_each_patient_and_keeps_its_rows_together():
    # Patient 7 has five ECGs, patient 3 two, patient 9 one; rows are not in patient order.
    df = pd.DataFrame({"row": [0, 1, 2, 3, 4, 5, 6, 7], "PatNR": [7, 3, 7, 9, 7, 3, 7, 7],
                       "ecg_rank": [0, 0, 1, 0, 2, 1, 3, 4]})
    s = PatientSeries(df, patients_per_batch=2, max_ecgs=3, shuffle=False, seed=0)
    batches = list(iter(s))
    assert batches == [[1, 5, 0, 4, 7], [3]]  # patient 3 in full; patient 7 evenly spread: ranks 0, 2, 4
    patnr = df.sort_values("row")["PatNR"].to_numpy()
    slot, pats, n_max = series_slots(np.array(batches[0]), patnr)
    assert slot.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2]] and pats.tolist() == [3, 7] and n_max == 3
    for b in PatientSeries(df, 2, 3, shuffle=True, seed=1):
        pat = patnr[b]
        assert all(np.sum(pat == p) <= 3 for p in np.unique(pat))
        assert (np.diff(np.flatnonzero(np.r_[True, pat[1:] != pat[:-1]])) > 0).all() and len(np.unique(pat)) == np.sum(np.r_[True, pat[1:] != pat[:-1]])
