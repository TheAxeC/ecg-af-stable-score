"""The objective's terms and the patient sampler decide what the model is trained on."""

import numpy as np
import pandas as pd
import torch

from stable_af.objective import stable_loss
from stable_af.train_stable import PatientBatches, batch_structure


def _batch(scale=1.0):
    # Three patients: 0 (AF, age 60) with two ECGs, 1 (no AF, age 60) with two, 2 (no AF, age 90) with one.
    s = torch.tensor([2.0, 1.0, 0.0, 0.5, -1.0]) * scale
    logits = torch.stack([torch.zeros_like(s), s], dim=1)
    y = torch.tensor([1, 1, 0, 0, 0])
    pid = torch.tensor([0, 0, 1, 1, 2])
    age_p = torch.tensor([60.0, 60.0, 90.0])
    y_p = torch.tensor([1, 0, 0])
    pairs = torch.tensor([[0, 1], [2, 3]])
    return logits, y, pid, age_p, y_p, pairs


def test_terms_by_hand():
    logits, y, pid, age_p, y_p, pairs = _batch()
    _, t = stable_loss(logits, y, pid, age_p, y_p, pairs, 1.0, 1.0, 5.0, "ratio")
    u = np.array([1.5, 0.25, -1.0])
    k = np.exp(-np.array([[0, 0, 900], [0, 0, 900], [900, 900, 0]]) / 50.0)
    w = np.array([k[0, 1], k[0, 2]])
    rank = (w * np.log1p(np.exp([u[1] - u[0], u[2] - u[0]]))).sum() / w.sum()
    assert np.isclose(float(t["rank"]), rank, atol=1e-6)
    assert np.isclose(float(t["V"]), (1.0 + 0.25) / 2 / 2)
    num = sum(k[i, j] * (u[i] - u[j]) ** 2 for i in range(3) for j in range(3) if i != j)
    den = 2 * sum(k[i, j] for i in range(3) for j in range(3) if i != j)
    assert np.isclose(float(t["tau2"]), num / den, atol=1e-6)
    assert np.isclose(float(t["stab"]), float(t["V"]) / float(t["tau2"]), rtol=1e-5)


def test_ratio_term_ignores_score_scale_and_additive_does_not():
    a = stable_loss(*_batch(1.0), 0.0, 1.0, 5.0, "ratio")[1]["stab"]
    b = stable_loss(*_batch(0.1), 0.0, 1.0, 5.0, "ratio")[1]["stab"]
    assert np.isclose(float(a), float(b), rtol=1e-5)
    c = stable_loss(*_batch(1.0), 0.0, 1.0, 5.0, "additive")[1]["stab"]
    d = stable_loss(*_batch(0.1), 0.0, 1.0, 5.0, "additive")[1]["stab"]
    assert np.isclose(float(d), float(c) * 0.01, rtol=1e-5)


def test_sampler_takes_a_short_pair_when_one_exists():
    # Patient 1: ECGs at days 0, 100, 103 (one pair within 7 days); patient 2: days 0 and 50; patient 3: one ECG.
    t = pd.to_datetime("2010-01-01") + pd.to_timedelta([0, 100, 103, 0, 50, 0], unit="D")
    train = pd.DataFrame({"row": np.arange(6), "PatNR": [1, 1, 1, 2, 2, 3], "ecg_rank": [0, 1, 2, 0, 1, 0],
                          "gap_days": [np.nan, 100, 3, np.nan, 50, np.nan], "AcquisitionDateTime": t})
    s = PatientBatches(train, patients_per_batch=3, window=7, seed=0)
    for _ in range(5):
        batch = next(iter(s))
        assert sorted(batch) == [1, 2, 3, 4, 5]
    patnr = train["PatNR"].to_numpy()
    days = (t - t[0]).days.to_numpy().astype(float)
    pid, age_p, pairs, first = batch_structure(np.array([1, 2, 3, 4, 5]), patnr, days, np.full(6, 60.0), 7, "cpu")
    assert pid.tolist() == [0, 0, 1, 1, 2] and pairs.tolist() == [[0, 1]] and len(age_p) == 3


def test_detached_ratio_has_the_ratio_value_and_no_gradient_through_the_spread():
    logits, y, pid, _, y_p, pairs = _batch()
    age_p = torch.full((3,), 60.0)
    a = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "ratio")[1]["stab"]
    b = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "ratio_detached")[1]["stab"]
    assert np.isclose(float(a), float(b))
    # All three patients share an age; patient 2 has no pair, so its score reaches the stability term only through tau2.
    for mode, moved in (("ratio", True), ("ratio_detached", False)):
        x = logits.clone().requires_grad_(True)
        loss, _ = stable_loss(x, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, mode)
        ce_only, _ = stable_loss(x, y, pid, age_p, y_p, pairs, 0.0, 0.0, 5.0, mode)
        (g,) = torch.autograd.grad(loss - ce_only, x)
        assert (abs(float(g[4, 1])) > 1e-6) == moved


def test_bank_rank_compares_with_other_label_patients_of_similar_age():
    from stable_af.objective import PatientBank, bank_rank
    # Bank: patient 0 is the batch patient (AF, 60); 1 no AF at 60 with mean 1.0; 2 no AF at 90; 3 AF at 60.
    bank = PatientBank([60.0, 60.0, 90.0, 60.0], [1, 0, 0, 1], "cpu")
    bank.update(torch.tensor([0, 1, 2, 3]), torch.tensor([9.0, 1.0, 5.0, -3.0]))
    u = torch.tensor([0.5], requires_grad=True)
    r = bank_rank(u, torch.tensor([60.0]), torch.tensor([1]), torch.tensor([0]), bank, 5.0)
    k2 = np.exp(-900 / 50.0)
    expect = (np.log1p(np.exp(1.0 - 0.5)) + k2 * np.log1p(np.exp(5.0 - 0.5))) / (1 + k2)
    assert np.isclose(float(r.detach()), expect, atol=1e-6)
    r.backward()
    assert float(u.grad) < 0  # raising an AF patient's mean lowers the term
    # A no-AF batch patient is ranked below the AF patients in the bank.
    r0 = bank_rank(torch.tensor([0.5]), torch.tensor([60.0]), torch.tensor([0]), torch.tensor([1]), bank, 5.0)
    expect0 = (np.log1p(np.exp(0.5 - 9.0)) + np.log1p(np.exp(0.5 + 3.0))) / 2
    assert np.isclose(float(r0), expect0, atol=1e-6)


def test_distillation_term_is_the_cross_entropy_against_the_teacher_probability():
    logits, y, pid, age_p, y_p, pairs = _batch()
    q = torch.tensor([0.9, 0.9, 0.2, 0.2, 0.1])
    base, _ = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 0.0, 5.0, "additive")
    loss, t = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 0.0, 5.0, "additive", target=q, gamma=0.5)
    s = np.array([2.0, 1.0, 0.0, 0.5, -1.0])
    p = 1 / (1 + np.exp(-s))
    bce = -np.mean(q.numpy() * np.log(p) + (1 - q.numpy()) * np.log(1 - p))
    assert np.isclose(float(t["distill"]), bce, atol=1e-6)
    assert np.isclose(float(loss - base), 0.5 * bce, atol=1e-6)


def test_interval_term_penalises_only_what_the_interval_does_not_account_for():
    from stable_af.objective import pair_slope
    logits, y, pid, age_p, y_p, pairs = _batch()
    # Pair differences: patient 0 (2.0 vs 1.0) squared 1.0 at 0.5 years; patient 1 (0.0 vs 0.5) squared 0.25 at 0.01.
    gaps = torch.tensor([0.5, 0.01])
    _, t = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "interval", gaps=gaps, slope=1.0)
    assert np.isclose(float(t["stab"]), (max(1.0 - 0.5, 0) + max(0.25 - 0.01, 0)) / 2 / 2, atol=1e-6)
    _, t = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "interval", gaps=gaps, slope=4.0)
    assert np.isclose(float(t["stab"]), (0.0 + max(0.25 - 0.04, 0)) / 2 / 2, atol=1e-6)  # patient 0 within allowance
    assert np.isclose(t["slope"], (1.0 - 0.25) / (0.5 - 0.01), atol=1e-6)
    assert pair_slope(torch.tensor([1.0]), torch.tensor([0.3])) == 0.0


def test_within_age_contrast_rewards_label_features_and_not_age_features():
    from stable_af.objective import within_age_contrast
    # Four patients at age 50 and four at 80, half with AF in each age; one ECG each.
    y = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0])
    age = torch.tensor([50.0] * 4 + [80.0] * 4)
    pid = torch.arange(8)
    label_dir = torch.nn.functional.normalize(torch.stack([y.float() * 2 - 1, torch.full((8,), 0.3)], 1), dim=1)
    age_dir = torch.nn.functional.normalize(torch.stack([(age - 65) / 15, torch.full((8,), 0.3)], 1), dim=1)
    by_label = within_age_contrast(label_dir, y, pid, age, 5.0, 0.1)
    by_age = within_age_contrast(age_dir, y, pid, age, 5.0, 0.1)
    assert float(by_label) < float(by_age)
    # A second ECG of the same patient is never a positive for it.
    z = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
    two = within_age_contrast(z, torch.tensor([1, 1, 0]), torch.tensor([0, 0, 1]), torch.full((3,), 60.0), 5.0, 0.1)
    assert float(two) == 0.0


def test_detached_ratio_divides_by_the_running_tau2_when_given():
    logits, y, pid, age_p, y_p, pairs = _batch()
    _, own = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "ratio_detached")
    _, run = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "ratio_detached", tau2_ref=2.0)
    assert np.isclose(float(own["stab"]), float(own["V"]) / float(own["tau2"]), rtol=1e-5)
    assert np.isclose(float(run["stab"]), float(run["V"]) / 2.0, rtol=1e-6)


def test_stability_terms_use_the_given_score_when_one_is_passed():
    logits, y, pid, age_p, y_p, pairs = _batch()
    z = torch.tensor([0.4, 0.0, -1.0, -0.6, 1.2])
    _, t = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "additive", stab_score=z)
    assert np.isclose(float(t["V"]), (0.4 ** 2 + 0.4 ** 2) / 2 / 2, atol=1e-6)
    assert np.isclose(float(t["ce"]), float(torch.nn.functional.cross_entropy(logits, y)), atol=1e-6)


def test_tolerance_term_penalises_only_the_excess_over_the_tolerance():
    logits, y, pid, age_p, y_p, pairs = _batch()
    tol = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "tolerance", tolerance=0.6)[1]
    # pair differences 1.0 and 0.5: only 0.4 of the first exceeds the tolerance
    assert np.isclose(float(tol["stab"]), (0.4 ** 2 + 0.0) / 2 / 2, atol=1e-6)
    zero = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "tolerance", tolerance=0.0)[1]
    add = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "additive")[1]
    assert np.isclose(float(zero["stab"]), float(add["stab"]), atol=1e-7)


def _stab_grad(mode):
    def grad(beta):
        logits, y, pid, age_p, y_p, pairs = _batch()
        logits = logits.clone().requires_grad_(True)
        loss, _ = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, beta, 5.0, mode)
        loss.backward()
        return logits.grad[:, 1] - logits.grad[:, 0]
    return grad(1.0) - grad(0.0)


def test_directed_term_moves_only_the_score_the_label_does_not_support():
    logits, y, pid, age_p, y_p, pairs = _batch()
    d = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "directed")[1]
    a = stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "additive")[1]
    assert np.isclose(float(d["stab"]), float(a["stab"]), atol=1e-7)
    g = _stab_grad("directed")
    # AF pair (scores 2 and 1): only the lower ECG moves, and upwards; no-AF pair (0 and 0.5): only the higher, downwards
    assert float(g[0]) == 0.0 and float(g[1]) < 0.0
    assert float(g[2]) == 0.0 and float(g[3]) > 0.0
    assert float(g[4]) == 0.0
    ga = _stab_grad("additive")
    assert float(ga[0]) > 0.0 and float(ga[1]) < 0.0


def test_soft_rank_term_ignores_scale_and_shift_and_rises_with_rank_distance():
    logits, y, pid, age_p, y_p, pairs = _batch()
    base = float(stable_loss(logits, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "soft_rank")[1]["stab"])
    moved = logits.clone(); moved[:, 1] = 3.0 * moved[:, 1] - 2.0
    assert np.isclose(float(stable_loss(moved, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "soft_rank")[1]["stab"]), base, rtol=1e-5)
    closer = logits.clone(); closer[1, 1] = 1.9
    assert float(stable_loss(closer, y, pid, age_p, y_p, pairs, 0.0, 1.0, 5.0, "soft_rank")[1]["stab"]) < base


def test_soft_rank_gradient_has_no_component_along_the_score_scale():
    logits, y, pid, age_p, y_p, pairs = _batch()
    g = _stab_grad("soft_rank")
    s = logits[:, 1] - logits[:, 0]
    assert abs(float((g * s).sum())) < 1e-5 and abs(float(g.sum())) < 1e-5
