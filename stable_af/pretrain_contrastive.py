"""Same-patient contrastive pretraining of the published CNN, the first stage of a comparator arm of the stable score.

Without labels, two ECGs of the same patient are pulled together and ECGs of other patients pushed apart: each
step takes a batch of training patients (stable_af.train_stable.PatientBatches, two ECGs of every patient that
has two or more, a pair within 7 days when there is one), keeps the patients with two ECGs, draws a random view of
each ECG (stable_af.augment) and applies the symmetric InfoNCE loss to a projection of the network's features
(two linear layers to 128 dimensions, unit length) at --temperature. The checkpoint with the lowest loss on the
validation patients is kept; its AttiaNet weights are the start of stable_af.train_baseline --init, which
trains the AF classifier with cross-entropy as the second stage.

Outputs in <out>: summary.json and model.pt (AttiaNet weights).

    python -m stable_af.pretrain_contrastive <signals.npy> <index.parquet> <out> --fold 0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from stable_af import augment, cohort
from stable_af.model import AttiaNet
from stable_af.train_baseline import SAMPLE_SCALE, ECGRows, pick_device, use_bf16
from stable_af.train_stable import PatientBatches


def pair_positions(rows, patnr):
    """Positions (a, b) of the two ECGs of each batch patient that has two; the sampler puts them side by side."""
    pat = patnr[rows]
    first = np.flatnonzero(np.r_[True, pat[1:] != pat[:-1]])
    count = np.diff(np.r_[first, len(pat)])
    a = first[count == 2]
    return a, a + 1


def info_nce(za, zb, temperature):
    """Symmetric InfoNCE: za[i] and zb[i] are the positive pair, every other row of the batch a negative."""
    logits = za @ zb.T / temperature
    target = torch.arange(len(za), device=za.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("signals")
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patients-per-batch", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--window", type=float, default=7.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-patients", type=int, default=0, help="use only this many training patients (smoke test)")
    args = ap.parse_args(argv)
    t_start = time.time()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    idx = pd.read_parquet(args.index).sort_values("row").reset_index(drop=True)
    if not np.array_equal(idx["row"].to_numpy(), np.arange(len(idx))):
        raise ValueError("index rows must be 0..n-1")
    idx["role"] = cohort.fold_roles(idx["fold"].to_numpy(), idx["val_u"].to_numpy(), args.fold)
    multi = idx.groupby("PatNR")["row"].transform("size") >= 2
    train = idx[(idx["role"] == "train") & multi]
    val = idx[(idx["role"] == "val") & multi]
    if args.max_patients:
        keep = np.random.default_rng(args.seed).choice(train["PatNR"].unique(), size=args.max_patients, replace=False)
        train = train[train["PatNR"].isin(keep)]
    patnr = idx["PatNR"].to_numpy()
    ds = ECGRows(args.signals, np.arange(len(idx)), idx["Label"].to_numpy())

    def loader(df, seed):
        return DataLoader(ds, batch_sampler=PatientBatches(df, args.patients_per_batch, args.window, seed),
                          num_workers=args.workers, pin_memory=device.type == "cuda")

    net = AttiaNet().to(device)
    proj = nn.Sequential(nn.Linear(net.head.in_features, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
    opt = torch.optim.AdamW(list(net.parameters()) + list(proj.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    print(f"[contrastive] fold {args.fold} device {device} | training patients with two or more ECGs "
          f"{train['PatNR'].nunique()} | val {val['PatNR'].nunique()}", flush=True)

    def step(x, r):
        a, b = pair_positions(r.numpy(), patnr)
        if len(a) < 2:
            return None
        x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
            z = proj(net.features(augment.view(x)))
        z = F.normalize(z.float(), dim=1)
        return info_nce(z[torch.as_tensor(a, device=device)], z[torch.as_tensor(b, device=device)], args.temperature)

    history, best = [], np.inf
    for epoch in range(args.epochs):
        net.train()
        proj.train()
        t0, total, nb = time.time(), 0.0, 0
        for x, _, r in loader(train, args.seed + epoch):
            loss = step(x, r)
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        sched.step()
        net.eval()
        proj.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for x, _, r in loader(val, 12345):
                loss = step(x, r)
                if loss is not None:
                    vt, vn = vt + float(loss), vn + 1
        rec = {"epoch": epoch, "train_loss": total / max(nb, 1), "val_loss": vt / max(vn, 1),
               "lr": opt.param_groups[0]["lr"], "epoch_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print("[contrastive] " + json.dumps(rec), flush=True)
        if rec["val_loss"] < best:
            best = rec["val_loss"]
            torch.save(net.state_dict(), out / "model.pt")
    summary = {"fold": args.fold, "seed": args.seed, "device": str(device),
               "settings": {k: v for k, v in vars(args).items() if k not in ("signals", "index", "out")},
               "train_patients": int(train["PatNR"].nunique()), "best_val_loss": best, "history": history,
               "seconds": round(time.time() - t_start, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
