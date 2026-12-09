"""First-ECG discrimination and short-interval reliability overall and by sex, on ml4af and on MIMIC-IV-ECG, the
proposed objective (arm A) against standard training (arm B), one run per training seed.

On ml4af a run's score is its out-of-fold test score (stable_af.swing.out_of_fold); on MIMIC-IV-ECG it is the mean
AF logit of its five fold models (stable_af.external.mimic_frame). For each cohort and each group (all patients,
then the patients of each sex) the comparison is stable_af.compare_seeds.compare_frames on the ECGs of that group:
each arm's level of first-ECG AUROC and AUPRC and of age-conditional reliability within 1, 7 and 30 days, the
difference A minus B, and a 95 percent interval for each level and each difference from the two-level bootstrap
over the group's patients and the training seeds. A patient's sex is the one recorded at the patient's first ECG,
as the cohort summary counts it, so a group keeps each of its patients whole, with all their ECGs and consecutive
pairs. ml4af codes sex 0 for male and 1 for female; MIMIC-IV codes M and F. The bootstrap of each cohort uses the
seed of its main comparison (stable_af.compare_seeds on ml4af, stable_af.external on MIMIC-IV-ECG), so the
all-patients rows repeat those comparisons' intervals exactly. Output is aggregates only:

    python -m stable_af.subgroups <ml4af_index> <mimic_cohort_index> <data_dir> <out.json> --a <tag> ... --b <tag> ...
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from stable_af.compare_seeds import compare_frames
from stable_af.external import mimic_frame, ml4af_frame
from stable_af.mimic import mimic_index

ML4AF_SEX = {"0": "male", "1": "female"}
MIMIC_SEX = {"M": "male", "F": "female"}


def patient_sex(patients, first_ecg, values, codes):
    """A Series of 'male' or 'female' per ECG, each ECG taking the sex recorded at its patient's first ECG."""
    first = pd.Series(pd.Series(values).astype(str).map(codes).to_numpy()[first_ecg], index=patients[first_ecg])
    return pd.Series(first.reindex(patients).to_numpy())


def with_sex(frames, sex):
    """Each frame with the column sex ('male' or 'female'), from a Series of sex labels aligned on the column row."""
    out = []
    for f in frames:
        f = f.copy()
        f["sex"] = sex.reindex(f["row"]).to_numpy()
        if f["sex"].isna().any():
            raise ValueError("an ECG has no sex label")
        out.append(f)
    return out


def groups(frames_a, frames_b):
    """(name, frames of A, frames of B) for all patients and for each sex, every frame kept sorted by row."""
    out = [("all", frames_a, frames_b)]
    for s in ("male", "female"):
        pick = lambda fs: [f[f["sex"] == s].reset_index(drop=True) for f in fs]
        out.append((s, pick(frames_a), pick(frames_b)))
    return out


def _one(args):
    cohort, name, fa, fb, boot, seed = args
    res = compare_frames(fa, fb, boot, seed)
    res["patients_with_af"] = int(fa[0].loc[fa[0]["first_ecg"], "Label"].sum())
    return cohort, name, res


SEEDS = {"ml4af": 20261204, "mimic": 20261205}


def subgroups(ml_index, mi_cohort, data_dir, a_tags, b_tags, boot=2000, workers=6):
    data_dir = Path(data_dir)
    ml_sex = patient_sex(ml_index["PatNR"].to_numpy(), ml_index["first_ecg"].to_numpy(), ml_index["Gender"], ML4AF_SEX)
    ml_sex.index = ml_index["row"].to_numpy()
    mi_index = mimic_index(mi_cohort)
    mi_sex = patient_sex(mi_index["PatNR"].to_numpy(), mi_index["first_ecg"].to_numpy(), mi_cohort["gender"], MIMIC_SEX)
    mi_sex.index = mi_index["row"].to_numpy()
    cohorts = {
        "ml4af": (with_sex([ml4af_frame(ml_index, data_dir / t) for t in a_tags], ml_sex),
                  with_sex([ml4af_frame(ml_index, data_dir / t) for t in b_tags], ml_sex)),
        "mimic": (with_sex([mimic_frame(mi_index, data_dir / "mimic" / "pred" / t) for t in a_tags], mi_sex),
                  with_sex([mimic_frame(mi_index, data_dir / "mimic" / "pred" / t) for t in b_tags], mi_sex)),
    }
    jobs = [(c, name, fa, fb, boot, SEEDS[c]) for c, (a, b) in cohorts.items() for name, fa, fb in groups(a, b)]
    out = {"a_tags": list(a_tags), "b_tags": list(b_tags), "boot": boot, "ml4af": {}, "mimic": {}}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for cohort, name, res in ex.map(_one, jobs):
            out[cohort][name] = res
            print(f"[subgroups] {cohort} {name}: rho_7 difference {res['differences']['rho_7']['difference']:.4f}",
                  flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ml4af_index")
    ap.add_argument("mimic_index", help="the MIMIC cohort index written by stable_af.mimic cohort")
    ap.add_argument("data_dir", help="holds <tag>/fold<k>/predictions.parquet and mimic/pred/<tag>/predictions.parquet")
    ap.add_argument("out")
    ap.add_argument("--a", nargs="+", required=True, help="run tags of the proposed objective, one per seed")
    ap.add_argument("--b", nargs="+", required=True, help="run tags of standard training, one per seed")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    out = subgroups(pd.read_parquet(args.ml4af_index), pd.read_parquet(args.mimic_index), args.data_dir, args.a,
                    args.b, args.boot, workers=args.workers)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
