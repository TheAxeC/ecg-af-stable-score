"""Write the comparator table and the calibration table of the stable score from the committed aggregates.

Every row comes from a comparison over training seeds and patients (stable_af.compare_seeds,
results/compare_seeds/<name>.json) on the out-of-fold test predictions of all five folds: the levels of the arm and
of the method (each the mean over its five training seeds), and the method minus the arm with its 95 percent
interval from the bootstrap over patients and seeds. Non-inferiority (margins 0.01, 0.02 and 0.01 on first-ECG
AUROC, AUPRC and mean within-age AUROC) is tested against standard training only. Arms that read more than one
single-ECG run (inference averaging, the five-seed ensemble) are also compared with the same operation applied to
the method. The calibration table reads results/calibration/<tag>.json. The external validation table reads
results/mimic/external.json (stable_af.external) when it exists, and the table by sex reads
results/subgroups/subgroups.json (stable_af.subgroups) when it exists.

Outputs in <results>/tables: comparators.md, comparators.csv, calibration.md, calibration.csv, and external.md and
external.csv, and subgroups.md and subgroups.csv.

    python -m stable_af.tables <results_dir>
"""

import argparse
import csv
import json
from pathlib import Path

METHOD = "stable_add_b0.3"
SEEDS = (0, 1, 2, 3, 4)
COMPARISONS = [
    ("method_vs_baseline", "Standard training"),
    ("method_vs_stable_ce", "Patient batches without the stability term"),
    ("method_vs_mcdrop", "MC dropout"),
    ("method_vs_cons", "Augmentation consistency"),
    ("method_vs_contrast_ft", "Same-patient contrastive pretraining"),
    ("method_vs_avg_baseline", "Inference averaging"),
    ("method_vs_ens5_baseline", "Five-seed ensemble"),
    ("avg_method_vs_avg_baseline", "Inference averaging, both averaged"),
    ("ens5_method_vs_ens5_baseline", "Five-seed ensemble, both ensembled"),
]
MEASURES = [("rho_7", "rho within 7 days"), ("auroc", "AUROC"), ("auprc", "AUPRC"),
            ("mean_within_age_auroc", "Within-age AUROC")]
NAMES = dict(MEASURES)
CALIBRATION = [("baseline", "Standard training"), (METHOD, "Proposed objective"),
               ("stable_ce", "Patient batches without the stability term")]


def seed_tags(base):
    """The run tags of a setting's training seeds (seed 0 has no suffix)."""
    return [base if s == 0 else f"{base}_s{s}" for s in SEEDS]


def interval(d):
    return f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def comparator_rows(res):
    first = json.loads((res / "compare_seeds" / "method_vs_baseline.json").read_text())["differences"]
    rows = [{"arm": "Proposed objective", "comparison": "",
             **{f"{name}, arm": f"{first[k]['a']:.3f}" for k, name in MEASURES},
             **{f"{name}, method": f"{first[k]['a']:.3f}" for k, name in MEASURES},
             **{f"{name}, difference": "" for k, name in MEASURES}, "non-inferior": ""}]
    for name_, label in COMPARISONS:
        c = json.loads((res / "compare_seeds" / f"{name_}.json").read_text())
        d = c["differences"]
        row = {"arm": label, "comparison": name_}
        for k, name in MEASURES:
            row[f"{name}, arm"] = f"{d[k]['b']:.3f}"
            row[f"{name}, method"] = f"{d[k]['a']:.3f}"
            row[f"{name}, difference"] = interval(d[k])
        ni = c.get("non_inferiority")
        row["non-inferior"] = "" if ni is None else "yes" if all(v["met"] for v in ni.values()) else \
            "no (" + ", ".join(NAMES[k] for k, v in ni.items() if not v["met"]) + ")"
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


def yes_no(v):
    return "yes" if v else "no"


def external_rows(res):
    """The external validation on MIMIC-IV-ECG (results/mimic/external.json): the proposed objective against
    standard training, each the mean over its training seeds, the difference with its 95 percent interval over
    patients and seeds, and the test of the fixed design."""
    e = json.loads((res / "mimic" / "external.json").read_text())
    h1, h2, h3, nf = (e["hypothesis_1_mimic"], e["hypothesis_2_transfer"], e["hypothesis_3_first_pair_flips"],
                      e["near_far_af_mimic"])
    rows = []

    def add(measure, a, b, diff, ci, test):
        rows.append({"measure": measure, "proposed": f"{a:.3f}", "standard": f"{b:.3f}",
                     "difference": f"{diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", "test": test})

    d = h1["differences"]
    add("MIMIC: rho within 7 days", d["rho_7"]["a"], d["rho_7"]["b"], d["rho_7"]["difference"], d["rho_7"]["ci95"],
        f"higher: {yes_no(h1['holds'])}")
    for k, name in (("auroc", "first-ECG AUROC"), ("auprc", "first-ECG AUPRC")):
        ni = h1["non_inferiority"][k]
        add(f"MIMIC: {name}", d[k]["a"], d[k]["b"], d[k]["difference"], d[k]["ci95"],
            f"non-inferior (margin {ni['margin']}): {yes_no(ni['met'])}")
    k = "mean_within_age_auroc"
    add("MIMIC: mean within-age AUROC", d[k]["a"], d[k]["b"], d[k]["difference"], d[k]["ci95"], "")
    for k, name in (("auroc", "AUROC"), ("auprc", "AUPRC")):
        x = h2[f"{k}_drop"]
        add(f"Drop from ml4af to MIMIC: first-ECG {name}", x["a"], x["b"], x["difference"], x["difference_ci95"],
            f"smaller drop: {yes_no(h2['holds'][k])}")
    for cohort, name in (("ml4af", "ml4af"), ("mimic", "MIMIC")):
        x = h3[cohort]
        add(f"{name}: first-ECG flag flips within 7 days ({x['patients']} patients)", x["first_pair_flip"]["a"],
            x["first_pair_flip"]["b"], x["first_pair_flip"]["difference"], x["first_pair_flip"]["difference_ci95"],
            f"fewer: {yes_no(x['holds'])}")
    for k, name in (("v_near", f"V, near the first AF event ({nf['pairs']['near']} pairs)"),
                    ("v_far", f"V, far from it ({nf['pairs']['far']} pairs)"), ("ratio_near_far", "V near over V far")):
        x = nf[k]
        add(f"MIMIC AF patients: {name}", x["a"], x["b"], x["difference"], x["difference_ci95"], "")
    return rows


def subgroup_rows(res):
    """First-ECG AUROC and AUPRC and age-conditional reliability within 7 days on ml4af and MIMIC-IV-ECG, for all
    patients and for each sex (results/subgroups/subgroups.json): each arm's level over its training seeds with its
    95 percent interval, and the difference with its interval, both over the group's patients and the seeds."""
    g = json.loads((res / "subgroups" / "subgroups.json").read_text())
    rows = []
    for cohort, cname in (("ml4af", "ml4af"), ("mimic", "MIMIC-IV-ECG")):
        for group, gname in (("all", "all patients"), ("male", "male"), ("female", "female")):
            x = g[cohort][group]
            for k, name in (("auroc", "first-ECG AUROC"), ("auprc", "first-ECG AUPRC"), ("rho_7", "rho within 7 days")):
                d = x["differences"][k]
                rows.append({"cohort": cname, "group": f"{gname} ({x['patients']} patients, {x['patients_with_af']} with AF)",
                             "measure": name,
                             "proposed": f"{d['a']:.3f} [{d['a_ci95'][0]:.3f}, {d['a_ci95'][1]:.3f}]",
                             "standard": f"{d['b']:.3f} [{d['b_ci95'][0]:.3f}, {d['b_ci95'][1]:.3f}]",
                             "difference": f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"})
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
    if (res / "mimic" / "external.json").exists():
        write(external_rows(res), out, "external", [("Measure", "measure"), ("Proposed objective", "proposed"),
                                                    ("Standard training", "standard"), ("Difference", "difference"),
                                                    ("Test", "test")])
    if (res / "subgroups" / "subgroups.json").exists():
        write(subgroup_rows(res), out, "subgroups", [("Cohort", "cohort"), ("Patients", "group"), ("Measure", "measure"),
                                                     ("Proposed objective", "proposed"), ("Standard training", "standard"),
                                                     ("Difference", "difference")])
    print("tables:", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
