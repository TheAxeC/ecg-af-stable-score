"""Train the published CNN (stable_af.model.AttiaNet) with standard cross-entropy on one fold.

As in Gruwez et al. 2023 and Attia et al. 2019: training uses every ECG of the training patients, each with
its patient's label; model selection and testing use the first ECG of each validation and test patient.
The checkpoint with the best validation first-ECG AUROC is kept.

Options that make the comparator arms of the stable score (the defaults give standard training):
    --consistency w   augmentation consistency: two random views of each ECG (stable_af.augment), cross-entropy
                      on both, plus w times the mean squared difference of their AF logits
    --augment         the two-view cross-entropy of --consistency also at weight 0 (augmented training alone)
    --aug-strength s  multiplies the view's amplitude scale, noise and time shift (stable_af.augment defaults)
    --age-matched     no-AF ECGs are drawn with weights that give them the AF ECGs' distribution over 5-year age
                      bins, at the same total number of draws per epoch
    --age-offset      age as model input: stable_af.model.AgeOffsetNet, AF logit g(ECG) + h(age)
    --init            start from a saved AttiaNet checkpoint (the contrastive pretraining arm)

Outputs in <out>:
    summary.json     settings, per-epoch validation metrics, test first-ECG AUROC and AUPRC, timing
    predictions.parquet  AF logit of every ECG of the validation and test patients (row, role, score);
                     patient-linked, so it stays in the cluster data folder
    model.pt         the selected weights

    python -m stable_af.train_baseline <signals.npy> <index.parquet> <out> --fold 0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from stable_af import augment, cohort
from stable_af.model import AgeOffsetNet, AttiaNet, af_score

# Raw samples are integers of about +/-5000 at most for a normal ECG; this constant puts them near unit scale.
SAMPLE_SCALE = 1000.0


class ECGRows(Dataset):
    def __init__(self, signals_path, rows, labels):
        self.signals_path = signals_path
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self._arr = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self._arr is None:  # opened per worker process
            self._arr = np.load(self.signals_path, mmap_mode="r")
        x = np.asarray(self._arr[self.rows[i]], dtype=np.int16)
        return torch.from_numpy(x.copy()), self.labels[i], self.rows[i]


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def use_bf16(device):
    """bf16 autocast only on GPUs with native bf16 (Ampere and later); on older GPUs it is emulated and slow."""
    return device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)


def predict(model, loader, device):
    model.eval()
    scores, rows = [], []
    with torch.no_grad():
        for x, _, r in loader:
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                logits = model(x)
            scores.append(af_score(logits.float()).cpu().numpy())
            rows.append(r.numpy())
    return np.concatenate(rows), np.concatenate(scores)


def age_matched_weights(age, label, width=5.0):
    """Sampling weight of each training ECG: 1 for AF; for no-AF, the AF share of the age bin over the no-AF share,
    rescaled so the weights sum to the number of ECGs."""
    b = np.floor(np.asarray(age, dtype=float) / width).astype(int)
    y = np.asarray(label)
    w = np.ones(len(y))
    n_af, n_no = max(int((y == 1).sum()), 1), max(int((y == 0).sum()), 1)
    for v in np.unique(b):
        i = b == v
        af, no = int((i & (y == 1)).sum()), int((i & (y == 0)).sum())
        if no:
            w[i & (y == 0)] = (af / n_af) / (no / n_no)
    return w * len(w) / w.sum()


def metrics(y, s):
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
            "n": int(len(y)), "positives": int(np.sum(y))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("signals")
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5, help="epochs without a better validation AUROC before stopping")
    ap.add_argument("--batch-size", type=int, default=64, help="64 won the fold-0 validation sweep over 256")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--consistency", type=float, default=0.0, help="weight of the augmentation-consistency term")
    ap.add_argument("--augment", action="store_true", help="two-view cross-entropy also at consistency weight 0")
    ap.add_argument("--aug-strength", type=float, default=1.0, help="factor on the augmentation's scale, noise and shift")
    ap.add_argument("--age-matched", action="store_true", help="draw no-AF ECGs with the AF age distribution")
    ap.add_argument("--age-offset", action="store_true", help="age as model input (AgeOffsetNet)")
    ap.add_argument("--init", help="start from this AttiaNet checkpoint")
    ap.add_argument("--max-train", type=int, default=0, help="use only this many training ECGs (smoke test)")
    ap.add_argument("--max-eval", type=int, default=0, help="use only this many ECGs per evaluation set (smoke test)")
    args = ap.parse_args(argv)

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    idx = pd.read_parquet(args.index)
    role = cohort.fold_roles(idx["fold"].to_numpy(), idx["val_u"].to_numpy(), args.fold)
    idx["role"] = role
    train = idx[idx["role"] == "train"]
    val_first = idx[(idx["role"] == "val") & idx["first_ecg"]]
    test_first = idx[(idx["role"] == "test") & idx["first_ecg"]]
    held_out = idx[idx["role"] != "train"]
    rng = np.random.default_rng(args.seed)
    if args.max_train:
        train = train.iloc[rng.choice(len(train), size=min(args.max_train, len(train)), replace=False)]
    if args.max_eval:
        val_first = val_first.iloc[:args.max_eval]
        test_first = test_first.iloc[:args.max_eval]
        kept = np.union1d(val_first["PatNR"].to_numpy(), test_first["PatNR"].to_numpy())
        held_out = held_out[held_out["PatNR"].isin(kept)]

    def loader(df, shuffle):
        ds = ECGRows(args.signals, df["row"].to_numpy(), df["Label"].to_numpy())
        if shuffle and args.age_matched:
            w = age_matched_weights(df["Age"].to_numpy(), df["Label"].to_numpy())
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(df), replacement=True,
                                            generator=torch.Generator().manual_seed(args.seed))
            return DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                              pin_memory=device.type == "cuda", persistent_workers=args.workers > 0, drop_last=True)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                          drop_last=shuffle)

    train_loader, val_loader = loader(train, True), loader(val_first, False)
    age_all = torch.as_tensor(idx.set_index("row").sort_index()["Age"].to_numpy(), dtype=torch.float32)
    if args.age_offset and not np.array_equal(np.sort(idx["row"].to_numpy()), np.arange(len(idx))):
        raise ValueError("index rows must be 0..n-1")
    model = (AgeOffsetNet() if args.age_offset else AttiaNet()).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))

    def forward(x, r):
        return model(x, age_all[r].to(device, non_blocking=True)) if args.age_offset else model(x)

    def predict_all(loader_):
        if not args.age_offset:
            return predict(model, loader_, device)
        model.eval()
        scores, rows = [], []
        with torch.no_grad():
            for x, _, r in loader_:
                x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                    logits = forward(x, r)
                scores.append(af_score(logits.float()).cpu().numpy())
                rows.append(r.numpy())
        return np.concatenate(rows), np.concatenate(scores)

    def view(x):
        s = args.aug_strength
        return augment.view(x, scale=s * augment.SCALE, noise=s * augment.NOISE, shift=int(round(s * augment.SHIFT)))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=2)
    loss_fn = torch.nn.CrossEntropyLoss()
    print(f"[baseline] fold {args.fold} device {device} bf16 {use_bf16(device)} | train ECGs {len(train)} | val first ECGs {len(val_first)} "
          f"| test first ECGs {len(test_first)} | params {sum(p.numel() for p in model.parameters())}", flush=True)

    history, best_auc, best_epoch, stale = [], -1.0, -1, 0
    for epoch in range(args.epochs):
        model.train()
        t0, total, n = time.time(), torch.zeros((), device=device), 0
        for x, y, r in train_loader:
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                if args.consistency or args.augment:
                    l1, l2 = forward(view(x), r).float(), forward(view(x), r).float()
                    loss = (loss_fn(l1, y) + loss_fn(l2, y)) / 2 + args.consistency * (
                        (af_score(l1) - af_score(l2)) ** 2).mean()
                else:
                    loss = loss_fn(forward(x, r).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(y)
            n += len(y)
        t_train = time.time() - t0
        rows, s = predict_all(val_loader)
        val = metrics(val_first.set_index("row").loc[rows, "Label"].to_numpy(), s)
        sched.step(val["auroc"])
        rec = {"epoch": epoch, "train_loss": float(total) / max(n, 1), "val_auroc": val["auroc"], "val_auprc": val["auprc"],
               "lr": opt.param_groups[0]["lr"], "train_seconds": round(t_train, 1),
               "epoch_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print("[baseline] " + json.dumps(rec), flush=True)
        if val["auroc"] > best_auc:
            best_auc, best_epoch, stale = val["auroc"], epoch, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    rows, s = predict_all(loader(held_out, False))
    pred = pd.DataFrame({"row": rows, "score": s.astype(np.float32)})
    pred["role"] = idx.set_index("row").loc[rows, "role"].to_numpy()
    pred.to_parquet(out / "predictions.parquet", index=False)
    by_row = pred.set_index("row")["score"]
    test = metrics(test_first["Label"].to_numpy(), by_row.loc[test_first["row"].to_numpy()].to_numpy())
    val = metrics(val_first["Label"].to_numpy(), by_row.loc[val_first["row"].to_numpy()].to_numpy())
    summary = {"fold": args.fold, "seed": args.seed, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "bf16": use_bf16(device),
               "settings": {k: v for k, v in vars(args).items() if k not in ("signals", "index", "out")},
               "sample_scale": SAMPLE_SCALE, "train_ecgs": int(len(train)), "best_epoch": best_epoch,
               "val_first_ecg": val, "test_first_ecg": test, "history": history,
               "seconds": round(time.time() - t_start, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[baseline] test first ECG " + json.dumps(test), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
