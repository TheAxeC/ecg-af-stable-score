"""Apply the choice rule of the stable score to the fold-0 development runs, on validation measures only.

The rule: among the candidate settings whose validation first-ECG AUROC and AUPRC are no worse than the reference
CNN's by more than the margins (0.01 and 0.02, on the point estimates), the one with the highest age-conditional
reliability rho. It is applied twice: to the stability term's settings (the method) and to the augmentation strength
and consistency weight of the augmentation-consistency arm. The reference is fold 0 of
<results>/swing/baseline_val.json. A candidate's measures are read from <results>/swing/<tag>_val.json when it
exists, otherwise from the validation measures in <results>/<tag>/fold0/summary.json.

    python -m stable_af.choose <results_dir>
"""

import argparse
import json
from pathlib import Path

MARGINS = {"auroc": 0.01, "auprc": 0.02}
CANDIDATES = {
    "method": ["dev_a1_b0.3", "dev_a1_b1", "dev_a1_b3", "dev_add_a1_b0.3", "dev2_add_a0_b0.3", "dev2_add_a0_b1",
               "dev2_add_a0_b3", "dev2_add_a0.3_b0.3", "dev2_det_a0_b0.3", "dev2_det_a0_b1"],
    "augmentation consistency": [f"dev_aug_s{s}_w{w}" for s in ("0.5", "0.25") for w in ("0", "0.1", "0.3", "1")],
}


def validation(res, tag):
    p = res / "swing" / f"{tag}_val.json"
    if p.exists():
        return json.loads(p.read_text())["fold0"]
    return json.loads((res / tag / "fold0" / "summary.json").read_text())["val"]


def choose(res, tags):
    """Every candidate's measures with its verdict, and the tag of the non-inferior one with the highest rho."""
    ref = validation(res, "baseline")
    rows = []
    for tag in tags:
        v = validation(res, tag)
        ok = all(v[k] > ref[k] - m for k, m in MARGINS.items())
        rows.append((tag, v["auroc"], v["auprc"], v["rho"], ok))
    passing = [r for r in rows if r[4]]
    return rows, max(passing, key=lambda r: r[3])[0] if passing else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    args = ap.parse_args(argv)
    res = Path(args.results)
    for name, tags in CANDIDATES.items():
        rows, best = choose(res, tags)
        print(name)
        for tag, auroc, auprc, rho, ok in rows:
            print(f"  {tag:22s} AUROC {auroc:.4f}  AUPRC {auprc:.4f}  rho {rho:.4f}  {'non-inferior' if ok else 'inferior'}")
        print(f"  chosen: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
