"""The published CNN keeps the shape of the Attia et al. 2019 supplementary figure."""

import torch

from stable_af.model import AttiaNet, af_score


def test_shapes_follow_the_published_network():
    model = AttiaNet().eval()
    x = torch.randn(3, 8, 5000)
    temporal = model.temporal(torch.nn.functional.pad(x, (0, 120)).transpose(1, 2).unsqueeze(1))
    assert temporal.shape == (3, 64, 10, 8)
    assert model.features(x).shape == (3, 128 * 10)
    logits = model(x)
    assert logits.shape == (3, 2)
    assert af_score(logits).shape == (3,)


def test_age_offset_adds_a_function_of_age_to_the_af_logit_only():
    import torch
    from stable_af.model import AgeOffsetNet, af_score
    torch.manual_seed(0)
    m = AgeOffsetNet().eval()
    x = torch.randn(3, 8, 5000)
    age = torch.tensor([30.0, 60.0, 90.0])
    with torch.no_grad():
        base = m.ecg(x)
        assert torch.allclose(m(x, age), base)  # h starts at zero
        m.h[-1].bias.fill_(0.7)
        out = m(x, age)
    assert torch.allclose(out[:, 0], base[:, 0])
    assert torch.allclose(af_score(out), af_score(base) + 0.7, atol=1e-5)


def test_age_film_starts_as_the_offset_model_and_its_modulation_depends_on_age():
    import torch
    from stable_af.model import AgeFiLMNet, af_score
    torch.manual_seed(0)
    m = AgeFiLMNet().eval()
    x = torch.randn(1, 8, 5000).repeat(2, 1, 1)
    age = torch.tensor([40.0, 80.0])
    with torch.no_grad():
        assert torch.allclose(m(x, age), m.ecg(x), atol=1e-5)  # modulation and offset start at zero
        for f in m.film:
            f.weight.normal_(0, 0.1)
        s = af_score(m(x, age))
    assert len(m.film) == 10
    assert abs(float(s[0] - s[1])) > 1e-4  # one ECG, two ages, two AF logits


def test_pinned_score_has_unit_batch_variance_and_its_logit_is_affine_in_it():
    import torch
    from stable_af.model import PinnedScoreNet, af_score
    torch.manual_seed(0)
    m = PinnedScoreNet().train()
    with torch.no_grad():
        m.a.fill_(2.0)
        m.c.fill_(-1.0)
        logits = m(torch.randn(6, 8, 5000))
    z = m.last_z
    assert abs(float(z.mean())) < 1e-5 and abs(float(z.var(unbiased=False)) - 1) < 1e-3
    assert torch.allclose(af_score(logits), 2.0 * z - 1.0, atol=1e-5)
