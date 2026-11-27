"""Write the comparator table and the calibration table of the stable score from the committed aggregates.

Every row comes from a paired comparison (stable_af.compare, results/compare/<proposed>_vs_<arm>.json) on the
out-of-fold test predictions of all five folds: the levels of the arm and of the method, and the method minus the
arm with its 95 percent interval (DeLong for first-ECG AUROC, patient bootstrap for the rest). Non-inferiority is
the compare file's verdict on first-ECG AUROC, AUPRC and mean within-age AUROC (margins 0.01, 0.02, 0.01). Arms
that read more than one single-ECG run (inference averaging, the five-seed ensemble) are also compared with the
same operation applied to the method. The calibration table reads results/calibration/<tag>.json.

Outputs in <results>/tables: comparators.md, comparators.csv, calibration.md, calibration.csv.

    python -m stable_af.tables <results_dir>
"""

import argparse
import csv
import json
from pathlib import Path

METHOD = "stable_add_b0.3"
ARMS = [
    (METHOD, "baseline", "Standard training"),
    (METHOD, "stable_ce", "Patient batches without the stability term"),
    (METHOD, "mcdrop", "MC dropout"),
    (METHOD, "cons", "Augmentation consistency"),
    (METHOD, "contrast_ft", "Same-patient contrastive pretraining"),
    (METHOD, "agematched", "Age-matched training"),
    (METHOD, "ageinput", "Age as model input"),
    (METHOD, "avg_baseline", "Inference averaging"),
    (METHOD, "ens5_baseline", "Five-seed ensemble"),
    (f"avg_{METHOD}", "avg_baseline", "Inference averaging, both averaged"),
    (f"ens5_{METHOD}", "ens5_baseline", "Five-seed ensemble, both ensembled"),
]
MEASURES = [("rho_7", "rho within 7 days"), ("auroc", "AUROC"), ("auprc", "AUPRC"),
            ("mean_within_age_auroc", "Within-age AUROC")]
NAMES = dict(MEASURES)
CALIBRATION = [("baseline", "Standard training"), (METHOD, "Proposed objective"),
               ("stable_ce", "Patient batches without the stability term")]


def interval(d):
    return f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def comparator_rows(res):
    first = json.loads((res / "compare" / f"{METHOD}_vs_baseline.json").read_text())["differences"]
    rows = [{"arm": "Proposed objective", "proposed": METHOD, "reference": METHOD,
             **{f"{name}, arm": f"{first[k]['proposed']:.3f}" for k, name in MEASURES},
             **{f"{name}, method": f"{first[k]['proposed']:.3f}" for k, name in MEASURES},
             **{f"{name}, difference": "" for k, name in MEASURES}, "non-inferior": ""}]
    for proposed, arm, label in ARMS:
        c = json.loads((res / "compare" / f"{proposed}_vs_{arm}.json").read_text())
        d = c["differences"]
        row = {"arm": label, "proposed": proposed, "reference": arm}
        for k, name in MEASURES:
            row[f"{name}, arm"] = f"{d[k]['reference']:.3f}"
            row[f"{name}, method"] = f"{d[k]['proposed']:.3f}"
            row[f"{name}, difference"] = interval(d[k])
        row["non-inferior"] = "yes" if all(v["met"] for v in c["non_inferiority"].values()) else \
            "no (" + ", ".join(NAMES[k] for k, v in c["non_inferiority"].items() if not v["met"]) + ")"
        rows.append(row)
    return rows


def calibration_rows(res):
    rows = []
    for tag, label in CALIBRATION:
        c = json.loads((res / "calibration" / f"{tag}.json").read_text())
        row = {"run": label}
        for stage in ("raw", "recalibrated"):
            for k, name in (("brier", "Brier"), ("ece", "ECE"), ("calibration_intercept", "intercept"),
                            ("calibration_slope", "slope")):
                row[f"{name}, {stage}"] = f"{c[stage][k]:.4f}" if k == "brier" else f"{c[stage][k]:.3f}"
        rows.append(row)
    return rows


def write(rows, out, name, md_cols):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(h for h, _ in md_cols) + " |", "|" + "---|" * len(md_cols)]
    lines += ["| " + " | ".join(r[k] for _, k in md_cols) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    args = ap.parse_args(argv)
    res = Path(args.results)
    out = res / "tables"
    out.mkdir(parents=True, exist_ok=True)
    comp = comparator_rows(res)
    cols = [("Arm", "arm")]
    for _, name in MEASURES:
        cols += [(f"{name}, arm", f"{name}, arm"), (f"{name}, method minus arm", f"{name}, difference")]
    cols.append(("Non-inferior", "non-inferior"))
    write(comp, out, "comparators", cols)
    cal = calibration_rows(res)
    write(cal, out, "calibration", [("Run" if k == "run" else k, k) for k in cal[0]])
    print("tables:", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
