"""The comparator arms built without training, the age-matched weights, the views and the calibration measures."""

import numpy as np
import pandas as pd
import torch

from stable_af import augment
from stable_af.arms import causal_mean
from stable_af.calibrate import calibration_line, ece
from stable_af.pretrain_contrastive import info_nce, pair_positions
from stable_af.train_baseline import age_matched_weights


def test_inference_average_uses_each_ecg_and_the_earlier_ones_of_its_patient():
    df = pd.DataFrame({"PatNR": [5, 5, 2, 5], "ecg_rank": [1, 0, 0, 2], "score": [3.0, 1.0, 7.0, 5.0]}, index=[10, 11, 12, 13])
    m = causal_mean(df)
    assert m.loc[11] == 1.0 and m.loc[10] == 2.0 and m.loc[13] == 3.0 and m.loc[12] == 7.0


def test_age_matched_weights_give_no_af_the_af_age_distribution():
    age = np.array([30, 31, 32, 33, 70, 71, 72, 73, 74, 75])
    y = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 0])
    w = age_matched_weights(age, y)
    no = y == 0
    young = age < 50
    share_af_young = (young & ~no).sum() / (~no).sum()
    share_no_young = w[young & no].sum() / w[no].sum()
    assert np.isclose(share_no_young, share_af_young) and np.isclose(w.sum(), len(w))


def test_view_keeps_shape_and_zeroes_the_shifted_in_samples():
    g = torch.Generator().manual_seed(0)
    x = torch.ones(4, 8, 500)
    v = augment.view(x, scale=0.0, noise=0.0, shift=50, generator=g)
    assert v.shape == x.shape
    assert ((v == 0) | (v == 1)).all() and (v == 0).any()


def test_contrastive_pairs_and_loss():
    patnr = np.array([1, 1, 2, 3, 3])
    a, b = pair_positions(np.arange(5), patnr)
    assert a.tolist() == [0, 3] and b.tolist() == [1, 4]
    z = torch.nn.functional.normalize(torch.eye(3), dim=1)
    assert float(info_nce(z, z, 0.1)) < float(info_nce(z, z[[1, 2, 0]], 0.1))


def test_calibration_of_a_calibrated_prediction():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.6, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    c, slope = calibration_line(y, p)
    assert abs(c) < 0.05 and abs(slope - 1) < 0.05 and ece(y, p) < 0.02
    c2, slope2 = calibration_line(y, np.clip(p * 2, 0, 0.99))
    assert c2 < -0.3
