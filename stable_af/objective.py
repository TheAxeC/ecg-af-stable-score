"""The stable within-age objective on one batch of patients.

A batch holds P patients with one or two ECGs each. With s the AF logit of an ECG, u_i the mean of
patient i's logits in the batch, a_i the patient's age and k(d) = exp(-d^2 / (2 h^2)) the age kernel:

    CE      cross-entropy of every ECG against its patient's label
    rank    sum_{i AF, j no AF} k(a_i - a_j) softplus(u_j - u_i) / sum k(a_i - a_j): an AF patient's
            mean score ranked above that of a no-AF patient of similar age
    V       mean over the batch's same-patient pairs within the window of (s_t - s_t')^2 / 2: the
            within-patient variance at short intervals
    tau2    sum_{i != j} k(a_i - a_j) (u_i - u_j)^2 / (2 sum_{i != j} k(a_i - a_j)): the variance
            between patients of similar age

    ratio           L = CE + alpha rank + beta V / tau2
    ratio_detached  L = CE + alpha rank + beta V / sg(tau2), sg a stop-gradient; with tau2_ref given, the
                    denominator is that value (the trainer's running mean of the batches' tau2) instead
    additive        L = CE + alpha rank + beta V
    interval        L = CE + alpha rank + beta V_int, on every same-patient pair of the batch at any interval:
                    V_int = mean over pairs of max((s_t - s_t')^2 - b d, 0) / 2, d the interval in years and b the
                    growth of the squared difference per year, estimated from the training pairs (no gradient)
    tolerance       L = CE + alpha rank + beta V_tol, V_tol = mean over pairs of max(|s_t - s_t'| - c, 0)^2 / 2: a
                    pair's difference up to the tolerance c (logit units) is free, and only the excess is penalised
    directed        L = CE + alpha rank + beta V_dir, V_dir the value of V with the gradient on one ECG of each pair:
                    for an AF patient the lower score is pulled up to sg(the higher), for a no-AF patient the higher
                    is pulled down to sg(the lower)
    soft_rank       L = CE + alpha rank + beta V_rank, V_rank = mean over pairs of (r_t - r_t')^2 / 2, r_e the soft rank
                    of ECG e among the batch's ECGs of other patients: r_e = mean_j sigmoid((s_e - s_j) / (T sd)),
                    sd the standard deviation of the batch's scores (with gradient) and T the rank temperature

The interval form penalises the variation a pair shows beyond what its interval accounts for. Variation that
grows with the time between two ECGs (a patient's progression) is left to the score, and the short-interval
variation is penalised in full; pairs further apart than the 7-day window, which the other forms ignore, add
to the penalty when their difference exceeds the allowance of their interval. pair_slope gives a batch's
least-squares slope of the squared difference on the interval, from which the trainer keeps a running b.

With a memory bank (PatientBank) the rank term compares the batch's patients with every other training
patient of the opposite label, through the bank's stored mean logits b_j (no gradient), with the same kernel:

    rank_bank  sum_{i in batch} sum_{j in bank, y_j != y_i} k(a_i - a_j) softplus(sign_i (b_j - u_i)) / sum k,
               sign_i = +1 for an AF patient i and -1 for a no-AF patient i

so each step sees every same-age patient of the other label, where a batch of 64 holds about 6 AF patients.

With a teacher target q_e for each ECG (the probability a patient-level teacher gives the ECG's patient), the
loss adds gamma times the binary cross-entropy of sigmoid(s_e) against q_e:

    distill    mean over the batch's ECGs of BCE(sigmoid(s_e), q_e)

The additive term pulls both ECGs of a pair together, so an AF patient's strongest ECG is pulled down towards
the weaker one, which lowers the scores at the top of the ranking that AUPRC is measured on. The tolerance form
leaves the small differences of a pair alone, so the term does not shrink every score towards one value; the
directed form makes a pair agree on the score that the patient's label supports, so it pulls no AF score down
and no no-AF score up. With c = 0 the tolerance form is the additive form, and the directed form has the
additive form's value with half its gradient.

The soft-rank form does not change when every score is scaled or shifted, and its gradient has no component along
that direction, so it can be lowered only by changing the order of the scores: a patient's ECGs move closer in
rank among the other patients. In rank units the sparse tail of high scores, where an AF patient's two ECGs can be
far apart in logit, weighs less than in the additive form.

V / tau2 is one minus the age-conditional reliability of the batch. The ratio form can lower it by spreading
the patient means apart, since its gradient also flows through tau2. The detached form keeps the value
scale-free but takes the gradient through V only, so the penalty keeps its strength relative to the current
spread of scores and can only be lowered by bringing a patient's scores together. The additive form has a
fixed weight and can be lowered by shrinking every score towards one value.
"""

import torch
import torch.nn.functional as F

MODES = ("ratio", "ratio_detached", "additive", "interval", "tolerance", "directed", "soft_rank")


def age_kernel(age, bandwidth):
    d = age[:, None] - age[None, :]
    return torch.exp(-(d * d) / (2.0 * bandwidth * bandwidth))


def patient_means(score, pid, n_patients):
    total = torch.zeros(n_patients, device=score.device, dtype=score.dtype).index_add_(0, pid, score)
    count = torch.zeros(n_patients, device=score.device, dtype=score.dtype).index_add_(0, pid, torch.ones_like(score))
    return total / count


class PatientBank:
    """Mean AF logit of every training patient from the last batch it was in, with its age and label."""

    def __init__(self, age, label, device):
        self.age = torch.as_tensor(age, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(label, dtype=torch.long, device=device)
        self.u = torch.zeros(len(self.age), device=device)
        self.seen = torch.zeros(len(self.age), dtype=torch.bool, device=device)

    def update(self, slot, u):
        self.u[slot] = u.detach().float()
        self.seen[slot] = True


def bank_rank(u, age_p, y_p, slot, bank, bandwidth):
    """Kernel-weighted softplus ranking of the batch patients against the other-label patients in the bank."""
    d = age_p[:, None] - bank.age[None, :]
    k = torch.exp(-(d * d) / (2.0 * bandwidth * bandwidth))
    other = (y_p[:, None] != bank.y[None, :]) & bank.seen[None, :]
    other[torch.arange(len(slot), device=u.device), slot] = False
    w = k * other
    if w.sum() == 0:
        return u.new_zeros(())
    sign = torch.where(y_p == 1, 1.0, -1.0).to(u.dtype)
    return (w * F.softplus(sign[:, None] * (bank.u[None, :] - u[:, None]))).sum() / w.sum()


def pair_slope(diff2, gap):
    """Least-squares slope of the squared pair differences on the pair intervals; 0 without spread in the intervals."""
    if len(gap) < 2:
        return 0.0
    g = gap - gap.mean()
    var = float((g * g).sum())
    return float((g * (diff2 - diff2.mean())).sum()) / var if var > 0 else 0.0


def within_age_contrast(z, y, pid, age, bandwidth, temperature):
    """Supervised contrastive loss among ECGs of similar age, on unit feature vectors z (N, D).

    For an anchor i, each positive p (same label, another patient) and each negative n (other label) is weighted
    by the age kernel k(a_i - a): loss_i = - sum_p k_ip log(e_ip / (e_ip + sum_n k_in e_in)) / sum_p k_ip with
    e_ij = exp(z_i . z_j / temperature). Since positives and negatives are both of the anchor's age, encoding age
    does not lower it; it is lowered only by features that separate the labels among patients of one age. The
    mean is taken over the AF anchors and over the no-AF anchors separately, then averaged."""
    k = age_kernel(age, bandwidth)
    sim = (z @ z.T) / temperature
    e = torch.exp(sim - sim.detach().max())
    other_patient = pid[:, None] != pid[None, :]
    pos = (y[:, None] == y[None, :]) & other_patient
    neg = y[:, None] != y[None, :]
    kp, kn = k * pos, k * neg
    neg_sum = (kn * e).sum(dim=1, keepdim=True)
    term = -torch.log(e / (e + neg_sum) + 1e-12)
    wp = kp.sum(dim=1)
    ok = (wp > 0) & (kn.sum(dim=1) > 0)
    per_anchor = (kp * term).sum(dim=1) / wp.clamp_min(1e-12)
    means = [per_anchor[ok & (y == c)].mean() for c in (0, 1) if bool((ok & (y == c)).any())]
    return torch.stack(means).mean() if means else z.new_zeros(())


def stable_loss(logits, y, pid, age_p, y_p, pairs, alpha, beta, bandwidth, mode="ratio", bank=None, slot=None,
                target=None, gamma=0.0, gaps=None, slope=0.0, tau2_ref=None, stab_score=None, tolerance=0.0, rank_temperature=0.1):
    """logits (N, 2); y (N,) ECG labels; pid (N,) patient index 0..P-1; age_p, y_p (P,) patient age and
    label; pairs (Q, 2) ECG positions of same-patient pairs within the window. With bank (PatientBank) and
    slot (P,) the bank rows of the batch patients, the rank term is bank_rank. With target (N,) teacher
    probabilities, gamma weights the distillation term. In the interval mode gaps (Q,) holds each pair's interval in
    years and slope the running growth b. tau2_ref (float) replaces the batch's tau2 as the denominator of the
    detached ratio. With stab_score (N,), the patient means, tau2 and V are computed on it instead of the AF
    logit (the standardised score of stable_af.model.PinnedScoreNet). tolerance is c of the tolerance mode, rank_temperature T of the soft_rank mode. Returns the
    loss and its terms."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    score = logits[:, 1] - logits[:, 0]
    ce = F.cross_entropy(logits, y)
    if stab_score is not None:
        score = stab_score
    u = patient_means(score, pid, len(age_p))
    k = age_kernel(age_p, bandwidth)
    pos, neg = y_p == 1, y_p == 0
    w = k * (pos[:, None] & neg[None, :])
    zero = score.new_zeros(())
    if bank is not None:
        rank = bank_rank(u, age_p, y_p, slot, bank, bandwidth)
    else:
        rank = (w * F.softplus(u[None, :] - u[:, None])).sum() / w.sum() if w.sum() > 0 else zero
    off = 1.0 - torch.eye(len(age_p), device=score.device, dtype=score.dtype)
    kd = k * off
    tau2 = (kd * (u[:, None] - u[None, :]) ** 2).sum() / (2.0 * kd.sum()) if kd.sum() > 0 else zero
    diff2 = (score[pairs[:, 0]] - score[pairs[:, 1]]) ** 2
    v = diff2.mean() / 2.0 if len(pairs) else zero
    batch_slope = 0.0
    if len(pairs) == 0:
        stab = zero
    elif mode == "interval":
        stab = torch.relu(diff2 - slope * gaps).mean() / 2.0
        batch_slope = pair_slope(diff2.detach(), gaps)
    elif mode == "tolerance":
        diff = score[pairs[:, 0]] - score[pairs[:, 1]]
        stab = (torch.relu(diff.abs() - tolerance) ** 2).mean() / 2.0
    elif mode == "directed":
        a, b = score[pairs[:, 0]], score[pairs[:, 1]]
        hi, lo = torch.maximum(a, b), torch.minimum(a, b)
        af = y[pairs[:, 0]] == 1
        stab = torch.where(af, (hi.detach() - lo) ** 2, (hi - lo.detach()) ** 2).mean() / 2.0
    elif mode == "soft_rank":
        z = (score[:, None] - score[None, :]) / (rank_temperature * score.std().clamp_min(1e-6))
        other = (pid[:, None] != pid[None, :]).to(score.dtype)
        r = (torch.sigmoid(z) * other).sum(dim=1) / other.sum(dim=1).clamp_min(1.0)
        stab = ((r[pairs[:, 0]] - r[pairs[:, 1]]) ** 2).mean() / 2.0
    elif mode == "ratio":
        stab = v / tau2.clamp_min(1e-6)
    elif mode == "ratio_detached":
        stab = v / (tau2.detach().clamp_min(1e-6) if tau2_ref is None else max(tau2_ref, 1e-6))
    else:
        stab = v
    distill = F.binary_cross_entropy_with_logits(score, target) if target is not None else zero
    loss = ce + alpha * rank + beta * stab + gamma * distill
    return loss, {"ce": ce.detach(), "rank": rank.detach(), "V": v.detach(), "tau2": tau2.detach(), "stab": stab.detach(),
                  "distill": distill.detach(), "u": u.detach(), "slope": batch_slope}
