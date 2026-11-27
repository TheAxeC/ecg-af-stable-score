"""Random views of a batch of ECGs for the augmentation-consistency and contrastive comparator arms.

Each view scales every ECG by a factor drawn uniformly from [1 - scale, 1 + scale], adds Gaussian noise of
standard deviation `noise` (in the trainer's scaled units, where a normal ECG spans about +/-5), and shifts it in
time by up to `shift` samples (500 Hz), the vacated samples set to zero. Leads are transformed together.
"""

import torch

SCALE = 0.1
NOISE = 0.02
SHIFT = 100


def view(x, scale=SCALE, noise=NOISE, shift=SHIFT, generator=None):
    """x (B, leads, samples) float. Returns one random view of every ECG."""
    b, _, n = x.shape
    dev = x.device
    f = 1 + (torch.rand(b, 1, 1, device=dev, generator=generator) * 2 - 1) * scale
    out = x * f + torch.randn(x.shape, device=dev, generator=generator) * noise
    k = torch.randint(-shift, shift + 1, (b,), device=dev, generator=generator)
    t = torch.arange(n, device=dev)[None, :] - k[:, None]
    valid = (t >= 0) & (t < n)
    idx = t.clamp(0, n - 1)[:, None, :].expand(-1, x.shape[1], -1)
    return torch.gather(out, 2, idx) * valid[:, None, :]
