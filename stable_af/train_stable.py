"""Train the published CNN with the stable within-age objective (stable_af.objective) on one fold.

Batches are built from patients: each epoch visits every training patient once, in a random order, and
takes one or two of its ECGs. A patient with consecutive ECGs at most --window days apart contributes one
such pair, drawn at random; any other patient with two or more ECGs contributes two drawn at random; a
patient with one ECG contributes it. Every ECG carries its patient's label, as in standard training.

Each epoch scores every ECG of the validation patients and records first-ECG AUROC and AUPRC, mean
within-age AUROC and the age-conditional reliability on validation pairs within --window days
(stable_af.swing.role_measures). The checkpoint with the best value of --select is kept. Test measures are
written only with --report-test, so development runs never look at the test patients.

With --age-offset the model is stable_af.model.AgeOffsetNet: the AF logit is g(ECG) + h(age); predictions also
carry score_ecg = g(ECG), and each epoch records the mean within-age AUROC of g alone. With --age-film the model is
stable_af.model.AgeFiLMNet: the same offset, and g(ECG, age) reads the ECG through age-modulated feature maps.
With --teacher (predictions.parquet of stable_af.train_teacher for the same fold) and --distill gamma, each
training ECG is also fitted to its patient's cross-fitted teacher probability (stable_af.objective, distill).
With --mode interval every same-patient pair of a batch enters the stability term with its interval, and the
growth b of the squared difference per year is a running mean (rate 0.01) of the batches' slopes, floored at 0.
With --mode tolerance a pair's score difference up to --tolerance c is free; with --mode directed an AF patient's
lower score is pulled up to the higher and a no-AF patient's higher score down to the lower; with --mode soft_rank
the term acts on the ECGs' soft ranks among the batch's other patients, at --rank-temperature (stable_af.objective).
With --init the network starts from a saved checkpoint (model.pt of an earlier run). With --tau2-running r the
detached ratio divides by a running mean of the batches' tau2 (rate r, started at the first batch's value)
instead of each batch's own tau2, so a batch with few same-age patients cannot make the penalty spike.
With --pinned the model is stable_af.model.PinnedScoreNet and the stability, ranking and spread terms act on its
standardised score z, so the additive term is the within-patient share of the score's variance.
With --contrast w the loss adds w times stable_af.objective.within_age_contrast on a projection of the network's
features (a linear layer to 128 dimensions, unit length; used only in training).

Outputs in <out>: summary.json, predictions.parquet (AF logit of every validation and test ECG; patient-linked,
it stays in the cluster data folder), model.pt.

    python -m stable_af.train_stable <signals.npy> <index.parquet> <out> --fold 0 --alpha 1 --beta 1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler

from stable_af import cohort, swing
from stable_af.model import AgeFiLMNet, AgeOffsetNet, AttiaNet, PinnedScoreNet, af_score
from stable_af.objective import MODES, PatientBank, stable_loss, within_age_contrast
from stable_af.train_baseline import SAMPLE_SCALE, ECGRows, metrics, pick_device, predict, use_bf16

SELECT = ("auroc", "mean_within_age_auroc", "rho")


class PatientBatches(Sampler):
    """Yields lists of signal-array rows, patients_per_batch patients at a time, one or two ECGs each."""

    def __init__(self, train, patients_per_batch, window, seed):
        d = train.sort_values(["PatNR", "ecg_rank"], kind="mergesort")
        self.rows = d["row"].to_numpy()
        patnr = d["PatNR"].to_numpy()
        self.start = np.flatnonzero(np.r_[True, patnr[1:] != patnr[:-1]])
        self.count = np.diff(np.r_[self.start, len(patnr)])
        gap = d["gap_days"].to_numpy()
        short = np.flatnonzero(np.isfinite(gap) & (gap <= window) & (d["ecg_rank"].to_numpy() > 0))
        owner = np.searchsorted(self.start, short, side="right") - 1
        self.short_start = np.searchsorted(owner, np.arange(len(self.start)), side="left")
        self.short_count = np.diff(np.r_[self.short_start, len(owner)])
        self.short = short
        self.ppb = patients_per_batch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return int(np.ceil(len(self.start) / self.ppb))

    def _pick(self, p):
        if self.short_count[p]:
            later = self.short[self.short_start[p] + self.rng.integers(self.short_count[p])]
            return [self.rows[later - 1], self.rows[later]]
        if self.count[p] >= 2:
            i = self.start[p] + self.rng.choice(self.count[p], size=2, replace=False)
            return [self.rows[i[0]], self.rows[i[1]]]
        return [self.rows[self.start[p]]]

    def __iter__(self):
        order = self.rng.permutation(len(self.start))
        for b in range(0, len(order), self.ppb):
            yield [int(r) for p in order[b:b + self.ppb] for r in self._pick(p)]


def batch_structure(rows, patnr, days, age, window, device):
    """Patient index of each ECG, patient ages, and the positions of same-patient pairs within the window."""
    pat = patnr[rows]
    _, first, pid = np.unique(pat, return_index=True, return_inverse=True)
    same = np.flatnonzero((pat[1:] == pat[:-1]) & (np.abs(days[rows][1:] - days[rows][:-1]) <= window))
    pairs = np.stack([same, same + 1], axis=1) if len(same) else np.zeros((0, 2), dtype=np.int64)
    age_p = np.zeros(len(first))
    np.add.at(age_p, pid, age[rows])
    age_p /= np.bincount(pid)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return t(pid, torch.long), t(age_p, torch.float32), t(pairs, torch.long), first


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("signals")
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the within-age ranking term")
    ap.add_argument("--beta", type=float, default=1.0, help="weight of the stability term")
    ap.add_argument("--mode", choices=MODES, default="ratio")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="score difference of a pair (logit units) left free by --mode tolerance")
    ap.add_argument("--rank-temperature", type=float, default=0.1,
                    help="temperature of --mode soft_rank, in units of the batch's score standard deviation")
    ap.add_argument("--rank-bank", action="store_true",
                    help="rank each batch patient against every other-label training patient in a memory bank")
    ap.add_argument("--age-offset", action="store_true",
                    help="score = g(ECG) + h(age), h a learned function of age (stable_af.model.AgeOffsetNet)")
    ap.add_argument("--age-film", action="store_true",
                    help="--age-offset with age-modulated feature maps in g (stable_af.model.AgeFiLMNet)")
    ap.add_argument("--teacher", help="teacher targets of this fold, predictions.parquet of stable_af.train_teacher")
    ap.add_argument("--distill", type=float, default=0.0, help="weight of the distillation term")
    ap.add_argument("--temperature", type=float, default=1.0, help="teacher logits are divided by this before the sigmoid")
    ap.add_argument("--pinned", action="store_true",
                    help="standardise the AF logit by batch normalisation and apply the stability term to it")
    ap.add_argument("--init", help="start from this checkpoint (model.pt of an earlier run of the same network)")
    ap.add_argument("--tau2-running", type=float, default=0.0,
                    help="rate of the running mean of tau2 used as the detached ratio's denominator; 0 uses each batch's")
    ap.add_argument("--contrast", type=float, default=0.0, help="weight of the within-age contrastive term")
    ap.add_argument("--contrast-temperature", type=float, default=0.1)
    ap.add_argument("--bandwidth", type=float, default=5.0, help="age kernel bandwidth in years")
    ap.add_argument("--window", type=float, default=swing.PRIMARY_WINDOW, help="days within which two ECGs form a pair")
    ap.add_argument("--select", choices=SELECT, default="auroc", help="validation measure that picks the checkpoint")
    ap.add_argument("--report-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--patients-per-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-patients", type=int, default=0, help="use only this many training patients (smoke test)")
    ap.add_argument("--max-epoch-batches", type=int, default=0, help="stop each epoch after this many batches (smoke test)")
    args = ap.parse_args(argv)
    age_model = args.age_offset or args.age_film
    if (args.teacher is None) != (args.distill == 0):
        raise ValueError("--teacher and a non-zero --distill go together")
    if args.contrast and age_model:
        raise ValueError("--contrast works on the published CNN only")
    if args.pinned and (age_model or args.contrast):
        raise ValueError("--pinned works on the published CNN without --contrast")

    t_start = time.time()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    idx = pd.read_parquet(args.index).sort_values("row").reset_index(drop=True)
    if not np.array_equal(idx["row"].to_numpy(), np.arange(len(idx))):
        raise ValueError("index rows must be 0..n-1")
    idx["role"] = cohort.fold_roles(idx["fold"].to_numpy(), idx["val_u"].to_numpy(), args.fold)
    train = idx[idx["role"] == "train"]
    if args.max_patients:
        keep = np.random.default_rng(args.seed).choice(train["PatNR"].unique(), size=args.max_patients, replace=False)
        train = train[train["PatNR"].isin(keep)]
    val = idx[idx["role"] == "val"]
    held_out = idx[idx["role"] != "train"]

    patnr = idx["PatNR"].to_numpy()
    days = (idx["AcquisitionDateTime"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy() / 86400.0
    age = idx["Age"].to_numpy().astype(np.float64)
    label = idx["Label"].to_numpy()

    train_pat = np.unique(train["PatNR"].to_numpy())
    target_of = None
    if args.teacher:
        t = pd.read_parquet(args.teacher)
        if not np.array_equal(np.sort(t["row"].to_numpy()), np.sort(train["row"].to_numpy())):
            raise ValueError("the teacher file does not cover exactly this fold's training ECGs")
        target_of = np.full(len(idx), np.nan, dtype=np.float32)
        target_of[t["row"].to_numpy()] = 1.0 / (1.0 + np.exp(-t["teacher"].to_numpy() / args.temperature))
    bank = None
    if args.rank_bank:
        firsts = train.sort_values(["PatNR", "ecg_rank"]).groupby("PatNR", sort=True)
        bank = PatientBank(firsts["Age"].mean().to_numpy(), firsts["Label"].first().to_numpy(), device)

    all_rows = ECGRows(args.signals, np.arange(len(idx)), label)
    sampler = PatientBatches(train, args.patients_per_batch, args.window, args.seed)
    train_loader = DataLoader(all_rows, batch_sampler=sampler, num_workers=args.workers,
                              pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)

    def eval_loader(df):
        ds = ECGRows(args.signals, df["row"].to_numpy(), df["Label"].to_numpy())
        return DataLoader(ds, batch_size=256, shuffle=False, num_workers=args.workers,
                          pin_memory=device.type == "cuda")

    val_loader = eval_loader(val)
    model = (AgeFiLMNet() if args.age_film else AgeOffsetNet() if args.age_offset
             else PinnedScoreNet() if args.pinned else AttiaNet()).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    proj = torch.nn.Linear(model.head.in_features, 128).to(device) if args.contrast else None
    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=2)
    print(f"[stable] fold {args.fold} device {device} bf16 {use_bf16(device)} | mode {args.mode} alpha {args.alpha} "
          f"beta {args.beta} | train patients {len(sampler.start)}, with a pair within {args.window} d "
          f"{int((sampler.short_count > 0).sum())} | val ECGs {len(val)}", flush=True)

    age_t = torch.as_tensor(age, dtype=torch.float32)

    def run(x, rows):
        if age_model:
            return model(x, age_t[rows].to(device, non_blocking=True))
        return model(x)

    def scored(df, loader):
        if not age_model:
            rows, s = predict(model, loader, device)
            d = df.set_index("row").loc[rows].reset_index()
            d["score"] = s
            return d
        model.eval()
        rows, s, g = [], [], []
        with torch.no_grad():
            for x, _, r in loader:
                x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                    ecg = model.ecg_logits(x, age_t[r].to(device))
                gs = af_score(ecg.float())
                s.append((gs + model.offset(age_t[r].to(device))).cpu().numpy())
                g.append(gs.cpu().numpy())
                rows.append(r.numpy())
        rows = np.concatenate(rows)
        d = df.set_index("row").loc[rows].reset_index()
        d["score"], d["score_ecg"] = np.concatenate(s), np.concatenate(g)
        return d

    pair_window = np.inf if args.mode == "interval" else args.window
    slope = 0.0
    tau2_run = None
    history, best, best_epoch, stale = [], -np.inf, -1, 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        sums = {k: torch.zeros((), device=device) for k in ("loss", "ce", "rank", "V", "tau2", "stab", "distill", "contrast")}
        nb = 0
        for x, y, r in train_loader:
            rows = r.numpy()
            pid, age_p, pairs, first = batch_structure(rows, patnr, days, age, pair_window, device)
            gaps = None
            if args.mode == "interval":
                p_np = pairs.cpu().numpy()
                gaps = torch.as_tensor(np.abs(days[rows][p_np[:, 1]] - days[rows][p_np[:, 0]]) / 365.25,
                                       dtype=torch.float32, device=device)
            y_p = torch.as_tensor(label[rows][first], dtype=torch.long, device=device)
            slot = None
            if bank is not None:
                slot = torch.as_tensor(np.searchsorted(train_pat, patnr[rows][first]), dtype=torch.long, device=device)
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                if proj is not None:
                    feats = model.features(x)
                    logits = model.head(feats)
                else:
                    logits = run(x, r)
            target = None
            if target_of is not None:
                target = torch.as_tensor(target_of[rows], device=device)
            loss, terms = stable_loss(logits.float(), y, pid, age_p, y_p, pairs, args.alpha, args.beta,
                                      args.bandwidth, args.mode, bank, slot, target, args.distill, gaps, slope,
                                      tau2_run if args.tau2_running else None,
                                      model.last_z.float() if args.pinned else None, args.tolerance,
                                      args.rank_temperature)
            if args.tau2_running and float(terms["tau2"]) > 0:
                t2 = float(terms["tau2"])
                tau2_run = t2 if tau2_run is None else (1 - args.tau2_running) * tau2_run + args.tau2_running * t2
            if args.mode == "interval" and len(pairs) >= 2:
                slope = 0.99 * slope + 0.01 * max(terms["slope"], 0.0)
            con = torch.zeros((), device=device)
            if proj is not None:
                z = torch.nn.functional.normalize(proj(feats.float()), dim=1)
                age_e = torch.as_tensor(age[rows], dtype=torch.float32, device=device)
                con = within_age_contrast(z, y, pid, age_e, args.bandwidth, args.contrast_temperature)
                loss = loss + args.contrast * con
            terms["contrast"] = con.detach()
            if bank is not None:
                bank.update(slot, terms["u"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums["loss"] += loss.detach()
            for k in sums:
                if k != "loss":
                    sums[k] += terms[k]
            nb += 1
            if args.max_epoch_batches and nb >= args.max_epoch_batches:
                break
        t_train = time.time() - t0
        dv = scored(val, val_loader)
        meas = swing.role_measures(dv, args.window)
        if age_model:
            meas["ecg_only_mean_within_age_auroc"] = swing.role_measures(
                dv.assign(score=dv["score_ecg"]), args.window)["mean_within_age_auroc"]
        sched.step(meas["auroc"])
        rec = {"epoch": epoch, **{f"train_{k}": float(v) / max(nb, 1) for k, v in sums.items()},
               **{f"val_{k}": v for k, v in meas.items()}, "lr": opt.param_groups[0]["lr"], "slope": slope, "tau2_running": tau2_run,
               "train_seconds": round(t_train, 1), "epoch_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print("[stable] " + json.dumps(rec), flush=True)
        if meas[args.select] > best:
            best, best_epoch, stale = meas[args.select], epoch, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    d = scored(held_out, eval_loader(held_out))
    cols = ["row", "score", "role"] + (["score_ecg"] if age_model else [])
    d[cols].astype({c: np.float32 for c in cols if c.startswith("score")}).to_parquet(
        out / "predictions.parquet", index=False)
    summary = {"fold": args.fold, "seed": args.seed, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "bf16": use_bf16(device),
               "settings": {k: v for k, v in vars(args).items() if k not in ("signals", "index", "out")},
               "sample_scale": SAMPLE_SCALE, "train_patients": int(len(sampler.start)), "best_epoch": best_epoch,
               "val": swing.role_measures(d[d["role"] == "val"], args.window), "history": history,
               "seconds": round(time.time() - t_start, 1)}
    if args.report_test:
        test = d[d["role"] == "test"]
        summary["test_first_ecg"] = metrics(test.loc[test["first_ecg"], "Label"].to_numpy(),
                                            test.loc[test["first_ecg"], "score"].to_numpy())
        summary["test"] = swing.role_measures(test, args.window)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[stable] val " + json.dumps(summary["val"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
