"""MC dropout comparator arm: the reference CNN of one fold scored with its dropout layers active.

Every validation and test ECG is scored --passes times with dropout on and batch normalisation in its evaluation
form; the ECG's score is the mean AF logit over the passes. Outputs in <out>: summary.json, predictions.parquet
(row, score, role; patient-linked, it stays in the cluster data folder) and model.pt (the checkpoint it read).

    python -m stable_af.mc_dropout <signals.npy> <index.parquet> <out> --fold 0 --checkpoint <model.pt>
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from stable_af import cohort, swing
from stable_af.model import AttiaNet, af_score
from stable_af.train_baseline import SAMPLE_SCALE, ECGRows, pick_device, use_bf16


def dropout_on(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("signals")
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-eval", type=int, default=0, help="score only this many ECGs (smoke test)")
    args = ap.parse_args(argv)
    t_start = time.time()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    idx = pd.read_parquet(args.index)
    idx["role"] = cohort.fold_roles(idx["fold"].to_numpy(), idx["val_u"].to_numpy(), args.fold)
    held = idx[idx["role"] != "train"]
    if args.max_eval:
        held = held.iloc[:args.max_eval]
    model = AttiaNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    dropout_on(model)
    dl = DataLoader(ECGRows(args.signals, held["row"].to_numpy(), held["Label"].to_numpy()), batch_size=512,
                    shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    rows, scores = [], []
    with torch.no_grad():
        for x, _, r in dl:
            x = x.to(device, non_blocking=True).float() / SAMPLE_SCALE
            total = torch.zeros(len(x), device=device)
            for _ in range(args.passes):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16(device)):
                    total += af_score(model(x).float())
            scores.append((total / args.passes).cpu().numpy())
            rows.append(r.numpy())
    pred = pd.DataFrame({"row": np.concatenate(rows), "score": np.concatenate(scores).astype(np.float32)})
    pred["role"] = idx.set_index("row").loc[pred["row"], "role"].to_numpy()
    pred.to_parquet(out / "predictions.parquet", index=False)
    shutil.copy(args.checkpoint, out / "model.pt")
    d = idx.merge(pred[pred["role"] == "val"][["row", "score"]], on="row", how="inner")
    summary = {"fold": args.fold, "passes": args.passes, "checkpoint": Path(args.checkpoint).parent.parent.name,
               "device": str(device), "val": swing.role_measures(d), "seconds": round(time.time() - t_start, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[mc_dropout] val " + json.dumps(summary["val"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
