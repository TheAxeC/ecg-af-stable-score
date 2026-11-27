"""Train the patient-level teacher (stable_af.model.PatientTeacher) on one fold and write a target for every
training ECG.

The teacher reads all of a training patient's ECGs and gives one AF logit per patient. Its targets for the
single-ECG network (stable_af.train_stable --teacher) are cross-fitted: the training patients are split at
random into two halves, a teacher is trained on each half, and each patient's target comes from the teacher
that did not see that patient, so a target never repeats the patient's own label. Within each half, a random
tenth of its patients picks the checkpoint (best patient-level AUROC). Validation patients are scored by the
mean of the two teachers' logits, which gives the teacher's patient-level validation AUROC; test patients are
never read.

Each training step takes --patients-per-batch patients with at most --max-ecgs of their ECGs, drawn at random;
scoring takes up to --max-ecgs-score ECGs per patient, spread evenly over the patient's series.

Outputs in <out>: summary.json (aggregates), predictions.parquet (row and teacher logit of every training ECG,
the logit of its patient; patient-linked, it stays in the cluster data folder), model.pt (both teachers).

    python -m stable_af.train_teacher <signals.npy> <index.parquet> <out> --fold 0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Sampler

from stable_af import cohort
from stable_af.model import PatientTeacher
from stable_af.train_baseline import SAMPLE_SCALE, ECGRows, pick_device, use_bf16


class PatientSeries(Sampler):
    """Yields lists of signal-array rows, patients_per_batch patients at a time, at most max_ecgs ECGs each,
    each patient's rows consecutive and in time order. With shuffle the patients come in a random order and a
    longer series is subsampled at random; without, in PatNR order and subsampled evenly."""

    def __init__(self, df, patients_per_batch, max_ecgs, shuffle, seed):
        d = df.sort_values(["PatNR", "ecg_rank"], kind="mergesort")
        self.rows = d["row"].to_numpy()
        patnr = d["PatNR"].to_numpy()
        self.start = np.flatnonzero(np.r_[True, patnr[1:] != patnr[:-1]])
        self.count = np.diff(np.r_[self.start, len(patnr)])
        self.ppb, self.max_ecgs, self.shuffle = patients_per_batch, max_ecgs, shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return int(np.ceil(len(self.start) / self.ppb))

    def _pick(self, p):
        n = self.count[p]
        if n <= self.max_ecgs:
            i = np.arange(n)
        elif self.shuffle:
            i = np.sort(self.rng.choice(n, size=self.max_ecgs, replace=False))
        else:
            i = np.unique(np.linspace(0, n - 1, self.max_ecgs).round().astype(int))
        return self.rows[self.start[p] + i]

    def __iter__(self):
        order = self.rng.permutation(len(self.start)) if self.shuffle else np.arange(len(self.start))
        for b in range(0, len(order), self.ppb):
            yield [int(r) for p in order[b:b + self.ppb] for r in self._pick(p)]


def series_slots(rows, patnr):
    """Patient index and position within the patient of each ECG of a batch whose patients' rows are consecutive;
    also the PatNR of each batch patient and the longest series."""
    pat = patnr[rows]
    new = np.r_[True, pat[1:] != pat[:-1]]
    pid = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    pos = np.arange(len(rows)) - first[pid]
    return np.stack([pid, pos], axis=1), pat[first], int(pos.max()) + 1


def score_patients(model, loader, patnr, device):
    model.eval()
    out_pat, out_logit = [], []
    with torch.no_grad():
        for x, _, r in loader:
            slot, pats, n_max = series_slots(r.numpy(), patnr)
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                logit = model(x, torch.as_tensor(slot, device=device), len(pats), n_max)
            out_pat.append(pats)
            out_logit.append(logit.float().cpu().numpy())
    return pd.Series(np.concatenate(out_logit), index=np.concatenate(out_pat))


def patient_auroc(scores, label_of):
    return float(roc_auc_score(label_of.loc[scores.index].to_numpy(), scores.to_numpy()))


def train_half(args, signals, idx, fit, select, patnr, label_of, device, seed, tag):
    torch.manual_seed(seed)
    ds = ECGRows(signals, np.arange(len(idx)), idx["Label"].to_numpy())

    def loader(df, ppb, m, shuffle):
        return DataLoader(ds, batch_sampler=PatientSeries(df, ppb, m, shuffle, seed), num_workers=args.workers,
                          pin_memory=device.type == "cuda", persistent_workers=False)

    train_loader = loader(fit, args.patients_per_batch, args.max_ecgs, True)
    select_loader = loader(select, args.patients_per_batch, args.max_ecgs_score, False)
    model = PatientTeacher().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=2)
    history, best, best_state, stale = [], -np.inf, None, 0
    for epoch in range(args.epochs):
        model.train()
        t0, total, nb = time.time(), 0.0, 0
        for x, _, r in train_loader:
            slot, pats, n_max = series_slots(r.numpy(), patnr)
            y = torch.as_tensor(label_of.loc[pats].to_numpy(), dtype=torch.float32, device=device)
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                logit = model(x, torch.as_tensor(slot, device=device), len(pats), n_max)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
            if args.max_epoch_batches and nb >= args.max_epoch_batches:
                break
        auc = patient_auroc(score_patients(model, select_loader, patnr, device), label_of)
        sched.step(auc)
        rec = {"half": tag, "epoch": epoch, "train_loss": total / max(nb, 1), "select_patient_auroc": auc,
               "lr": opt.param_groups[0]["lr"], "epoch_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print("[teacher] " + json.dumps(rec), flush=True)
        if auc > best:
            best, stale = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, history, best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("signals")
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--patients-per-batch", type=int, default=32)
    ap.add_argument("--max-ecgs", type=int, default=8, help="ECGs per patient in a training step")
    ap.add_argument("--max-ecgs-score", type=int, default=32, help="ECGs per patient when scoring")
    ap.add_argument("--select-share", type=float, default=0.1, help="share of each half that picks the checkpoint")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-patients", type=int, default=0, help="use only this many training patients (smoke test)")
    ap.add_argument("--max-epoch-batches", type=int, default=0, help="stop each epoch after this many batches (smoke test)")
    args = ap.parse_args(argv)

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    idx = pd.read_parquet(args.index).sort_values("row").reset_index(drop=True)
    if not np.array_equal(idx["row"].to_numpy(), np.arange(len(idx))):
        raise ValueError("index rows must be 0..n-1")
    idx["role"] = cohort.fold_roles(idx["fold"].to_numpy(), idx["val_u"].to_numpy(), args.fold)
    patnr = idx["PatNR"].to_numpy()
    label_of = idx.groupby("PatNR")["Label"].first()
    train = idx[idx["role"] == "train"]
    val = idx[idx["role"] == "val"]

    rng = np.random.default_rng(args.seed)
    pats = np.unique(train["PatNR"].to_numpy())
    if args.max_patients:
        pats = np.sort(rng.choice(pats, size=args.max_patients, replace=False))
        train = train[train["PatNR"].isin(pats)]
    perm = rng.permutation(pats)
    halves = [np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])]
    print(f"[teacher] fold {args.fold} device {device} bf16 {use_bf16(device)} | training patients {len(pats)} "
          f"in halves of {len(halves[0])} and {len(halves[1])} | val patients {val['PatNR'].nunique()}", flush=True)

    def score(model, df):
        ds = ECGRows(args.signals, np.arange(len(idx)), idx["Label"].to_numpy())
        dl = DataLoader(ds, batch_sampler=PatientSeries(df, args.patients_per_batch, args.max_ecgs_score, False, 0),
                        num_workers=args.workers, pin_memory=device.type == "cuda")
        return score_patients(model, dl, patnr, device)

    targets, val_logits, history, states, select_auc = [], [], [], {}, {}
    for h, (own, other) in enumerate(((halves[0], halves[1]), (halves[1], halves[0]))):
        own = rng.permutation(own)
        n_sel = max(1, int(round(args.select_share * len(own))))
        sel, fit = own[:n_sel], own[n_sel:]
        model, hist, best = train_half(args, args.signals, idx, train[train["PatNR"].isin(fit)],
                                       train[train["PatNR"].isin(sel)], patnr, label_of, device, args.seed + h, h)
        history += hist
        select_auc[str(h)] = best
        states[f"half{h}"] = model.state_dict()
        targets.append(score(model, train[train["PatNR"].isin(other)]))
        val_logits.append(score(model, val))

    target = pd.concat(targets)
    assert target.index.is_unique and len(target) == len(pats)
    v = (val_logits[0] + val_logits[1].loc[val_logits[0].index]) / 2
    pred = pd.DataFrame({"row": train["row"].to_numpy(), "teacher": target.loc[train["PatNR"].to_numpy()].to_numpy()})
    pred.astype({"teacher": np.float32}).to_parquet(out / "predictions.parquet", index=False)
    torch.save(states, out / "model.pt")
    summary = {"fold": args.fold, "seed": args.seed, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "bf16": use_bf16(device),
               "settings": {k: v for k, v in vars(args).items() if k not in ("signals", "index", "out")},
               "sample_scale": SAMPLE_SCALE, "train_patients": int(len(pats)), "training_ecgs": int(len(pred)),
               "select_patient_auroc": select_auc,
               "crossfit_patient_auroc": patient_auroc(target, label_of),
               "val_patient_auroc": patient_auroc(v, label_of), "val_patients": int(len(v)),
               "history": history, "seconds": round(time.time() - t_start, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[teacher] " + json.dumps({k: summary[k] for k in ("crossfit_patient_auroc", "val_patient_auroc")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
