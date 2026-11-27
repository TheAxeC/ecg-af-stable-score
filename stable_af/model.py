"""The published CNN: the network of Attia et al. 2019 (Lancet 394:861-867, supplementary figure), which
Gruwez et al. 2023 retrained on this cohort.

Input is an ECG of 8 leads by 5000 samples, zero padded to 5120 along time. Nine residual blocks work along
time only (kernel K x 1, weights shared across leads); each halves the time axis, so 5120 becomes 10.
Blocks 1-3 use K=7 and 16 channels, 4-6 K=5 and 32, 7-9 K=3 and 64, with dropout 0.2 after each group of
three. A 1 x 8 convolution with 128 channels then fuses the leads, followed by batch norm, ReLU, dropout 0.2
and a fully connected layer to 2 classes (softmax).

Residual block, as in the supplementary figure: the main arm is BN, ReLU, conv (K x 1, stride 1), BN, ReLU,
conv (K x 1, stride 2); the skip arm is a 1 x 1 conv followed by max pooling by 2; the two arms are summed.
The tensor layout here is (batch, channels, time, leads).
"""

import torch
from torch import nn

N_LEADS = 8
N_SAMPLES = 5000
PADDED = 5120
GROUPS = ((7, 16), (5, 32), (3, 64))
BLOCKS_PER_GROUP = 3
DROPOUT = 0.2
FUSE_CHANNELS = 128


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        pad = (k // 2, 0)
        self.main = nn.Sequential(
            nn.BatchNorm2d(c_in), nn.ReLU(inplace=False),
            nn.Conv2d(c_in, c_out, (k, 1), stride=1, padding=pad),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=False),
            nn.Conv2d(c_out, c_out, (k, 1), stride=(2, 1), padding=pad),
        )
        self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1), nn.MaxPool2d((2, 1)))

    def forward(self, x):
        return self.main(x) + self.skip(x)


class AttiaNet(nn.Module):
    """Returns two logits per ECG; the AF score is softmax(logits)[:, 1], or equivalently logits[:, 1] - logits[:, 0]."""

    def __init__(self, n_leads=N_LEADS, n_classes=2):
        super().__init__()
        layers, c = [], 1
        for k, ch in GROUPS:
            for _ in range(BLOCKS_PER_GROUP):
                layers.append(ResBlock(c, ch, k))
                c = ch
            layers.append(nn.Dropout(DROPOUT))
        self.temporal = nn.Sequential(*layers)
        self.fuse = nn.Sequential(
            nn.Conv2d(c, FUSE_CHANNELS, (1, n_leads)),
            nn.BatchNorm2d(FUSE_CHANNELS), nn.ReLU(inplace=False), nn.Dropout(DROPOUT),
        )
        t_out = PADDED // 2 ** (len(GROUPS) * BLOCKS_PER_GROUP)
        self.head = nn.Linear(FUSE_CHANNELS * t_out, n_classes)

    def features(self, x):
        """x: (batch, leads, samples) float. Returns the flattened features before the output layer."""
        if x.shape[-1] < PADDED:
            x = nn.functional.pad(x, (0, PADDED - x.shape[-1]))
        x = x.transpose(1, 2).unsqueeze(1)  # (batch, 1, time, leads)
        x = self.fuse(self.temporal(x))     # (batch, 128, 10, 1)
        return x.flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


def af_score(logits):
    """The AF logit: log-odds of class 1 under the softmax."""
    return logits[:, 1] - logits[:, 0]


class AgeOffsetNet(nn.Module):
    """The published CNN g(ECG) plus a learned function h(age) added to the AF logit: score = g(ECG) + h(age).

    Cross-entropy on the sum leaves the network only what age does not already explain, so encoding age in the
    ECG features no longer lowers the loss. h is a small network on standardised age, started at zero."""

    def __init__(self, age_centre=60.0, age_scale=15.0, hidden=32):
        super().__init__()
        self.ecg = AttiaNet()
        self.age_centre, self.age_scale = age_centre, age_scale
        self.h = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)

    def offset(self, age):
        return self.h(((age - self.age_centre) / self.age_scale)[:, None].float())[:, 0]

    def ecg_logits(self, x, age):
        """The two logits of g(ECG), before the age offset."""
        return self.ecg(x)

    def forward(self, x, age):
        logits = self.ecg_logits(x, age)
        off = self.offset(age).to(logits.dtype)
        return torch.stack([logits[:, 0], logits[:, 1] + off], dim=1)


class AgeFiLMNet(AgeOffsetNet):
    """AgeOffsetNet whose ECG network reads each ECG relative to the patient's age.

    After every residual block and after the lead fusion, each channel c is modulated by the age:
    z_c -> (1 + gamma_c(age)) z_c + beta_c(age), with gamma and beta linear in a small embedding of standardised
    age and started at zero, so the network starts as AgeOffsetNet. The additive offset h(age) moves the AF
    logit of every ECG of an age by the same amount and cannot change the order within an age; the modulation
    lets the meaning of an ECG feature depend on age, which is what an order within an age can draw on."""

    def __init__(self, age_centre=60.0, age_scale=15.0, hidden=32):
        super().__init__(age_centre, age_scale, hidden)
        self.embed = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        widths = [m.main[-1].out_channels for m in self.ecg.temporal if isinstance(m, ResBlock)] + [FUSE_CHANNELS]
        self.film = nn.ModuleList(nn.Linear(hidden, 2 * c) for c in widths)
        for f in self.film:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def ecg_logits(self, x, age):
        e = self.embed(((age - self.age_centre) / self.age_scale)[:, None].float())
        if x.shape[-1] < PADDED:
            x = nn.functional.pad(x, (0, PADDED - x.shape[-1]))
        z = x.transpose(1, 2).unsqueeze(1)
        films = iter(self.film)

        def modulate(z):
            gamma, beta = next(films)(e).to(z.dtype).chunk(2, dim=1)
            return z * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]

        for m in self.ecg.temporal:
            z = m(z)
            if isinstance(m, ResBlock):
                z = modulate(z)
        z = modulate(self.ecg.fuse(z))
        return self.ecg.head(z.flatten(1))


class PatientTeacher(nn.Module):
    """A patient-level AF logit from all of a patient's ECGs: the published CNN's features of each ECG, a
    projection to `width` channels, and gated attention pooling over the patient's ECGs (Ilse et al. 2018):
    weight_e proportional to exp(w . (tanh(V h_e) * sigmoid(U h_e))), pooled = sum_e weight_e h_e, logit = head(pooled).
    It is used only in training, to give each training ECG its patient's target; inference stays one ECG."""

    def __init__(self, width=128, attention=64):
        super().__init__()
        self.ecg = AttiaNet()
        t_out = PADDED // 2 ** (len(GROUPS) * BLOCKS_PER_GROUP)
        self.proj = nn.Sequential(nn.Linear(FUSE_CHANNELS * t_out, width), nn.ReLU(), nn.Dropout(DROPOUT))
        self.att_v = nn.Linear(width, attention)
        self.att_u = nn.Linear(width, attention)
        self.att_w = nn.Linear(attention, 1)
        self.head = nn.Linear(width, 1)

    def forward(self, x, slot, n_patients, n_max):
        """x (N, leads, samples): the ECGs of the batch; slot (N, 2): patient index and position of each ECG.
        Returns one AF logit per patient, (n_patients,)."""
        h = self.proj(self.ecg.features(x))
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))[:, 0].float()
        grid = torch.full((n_patients, n_max), float("-inf"), device=h.device)
        grid[slot[:, 0], slot[:, 1]] = a
        w = torch.softmax(grid, dim=1)[slot[:, 0], slot[:, 1]]
        pooled = torch.zeros(n_patients, h.shape[1], device=h.device).index_add_(0, slot[:, 0], w[:, None] * h.float())
        return self.head(pooled)[:, 0]


class PinnedScoreNet(nn.Module):
    """The published CNN with its AF logit standardised: z = BN(g(ECG)), batch normalisation without affine
    parameters, so z has mean 0 and variance 1 over a training batch (running statistics at evaluation). The AF
    logit that cross-entropy reads is a z + c, with a and c learned. A stability penalty on z is therefore the
    within-patient variance as a share of the score's total variance: shrinking the scores cannot lower it, and
    spreading them cannot either, since the variance of z is fixed. forward returns the two logits and keeps
    z of the last call in self.last_z."""

    def __init__(self):
        super().__init__()
        self.net = AttiaNet()
        self.norm = nn.BatchNorm1d(1, affine=False)
        self.a = nn.Parameter(torch.tensor(1.0))
        self.c = nn.Parameter(torch.tensor(0.0))
        self.last_z = None

    def forward(self, x):
        raw = af_score(self.net(x).float())
        z = self.norm(raw[:, None])[:, 0]
        self.last_z = z
        s = self.a * z + self.c
        return torch.stack([torch.zeros_like(s), s], dim=1)
