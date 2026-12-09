"""Draw the Direction 1 figures of the ECG-AF FAIR concept note from measured results.

Each figure replaces a simulated one of the concept note with the same layout, drawn from the aggregates
of results/swing/<tag>.json (stable_af.swing). Standard training is the reproduced CNN (tag baseline);
the proposed objective is cross-entropy with patient batches plus the additive stability term
(tag stable_add_b0.3). Writes results/figures/d1_*.png, results/figures/trade_off.png (trade_off) and, when
results/mimic/external.json exists, results/figures/external.png (external).

    python -m stable_af.figures <results_dir>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "#2A78D6"
PROP = "#B5174F"
THIRD = "#E08A00"
INK = "#1F2328"
MUTED = "#5B6470"
GRID = "#E4E7EB"
LABEL_BASE = "Standard training"
LABEL_PROP = "Proposed objective"
RUNS = {"base": "baseline", "prop": "stable_add_b0.3"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=280, facecolor="white")
    plt.close(fig)


def bar_labels(ax, bars, fmt, dy):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt(b.get_height()), ha="center",
                color=INK, fontsize=13)


def repeat_density(s, out):
    """Pairs within 7 days on the two ECGs' first-ECG percentiles; cells under 10 pairs are blank."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.2), sharex=True, sharey=True)
    for ax, key, title, col in zip(axes, ("base", "prop"), (LABEL_BASE, LABEL_PROP), (BASE, PROP)):
        d = s[key]["deck"]["pair_density"]
        h = np.array(d["counts_both_orders"], dtype=float)
        h = np.where(h > 0, h, np.nan)
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("c", ["white", col])
        ax.imshow(np.log10(h).T, origin="lower", extent=(0, 100, 0, 100), cmap=cmap, aspect="equal")
        ax.plot([0, 100], [0, 100], color=MUTED, lw=1.2, ls="--")
        ax.set_title(title, color=INK, fontsize=14)
        ax.set_xlabel("Risk percentile, first ECG")
        ax.grid(False)
    axes[0].set_ylabel(f"Risk percentile, repeat ECG\nwithin {d['window_days']} days")
    fig.tight_layout()
    save(fig, out, "d1_repeat_density")


def flag_flips(s, out):
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    windows = ["1", "7", "30"]
    x = np.arange(3)
    w = 0.34
    for off, key, col, lab in ((-1, "base", BASE, LABEL_BASE), (1, "prop", PROP, LABEL_PROP)):
        v = [100 * s[key]["deck"]["flip_within_days"][k] for k in windows]
        bars = ax.bar(x + off * (w / 2 + 0.01), v, w, color=col, label=lab)
        bar_labels(ax, bars, lambda h: f"{h:.0f}%", 0.5)
    ax.set_xticks(x, [f"within {k} day" + ("s" if k != "1" else "") for k in windows])
    ax.set_ylim(0, 30)
    ax.set_ylabel("Pairs whose alert\nstatus flips (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=2, fontsize=12)
    fig.tight_layout()
    save(fig, out, "d1_flag_flips")


def variance(s, out):
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    names = [LABEL_PROP, LABEL_BASE]
    parts = [("age", "Between age bands", MUTED, "white"),
             ("between_patients", "Between patients of the same age", BASE, "white"),
             ("within_growing", "Within patient, growing with time between ECGs", THIRD, INK),
             ("within_short", "Within patient, short-interval variation", PROP, "white")]
    left = np.zeros(2)
    for key, lab, col, txt in parts:
        v = np.array([100 * s[k]["deck"]["variance_split"]["shares"][key] for k in ("prop", "base")])
        ax.barh(names, v, 0.5, left=left, color=col, label=lab, edgecolor="white", linewidth=2)
        for i in range(2):
            if v[i] >= 4:
                ax.text(left[i] + v[i] / 2, i, f"{v[i]:.0f}%", ha="center", va="center", color=txt,
                        fontsize=14, fontweight="bold")
        left += v
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the variance of the risk score (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncols=1, fontsize=12)
    fig.tight_layout()
    save(fig, out, "d1_variance")


def reliability(s, out):
    """Reliability over all ages and within age bands, both measured on pairs within 7 days."""
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    groups = [LABEL_BASE.replace(" ", "\n"), LABEL_PROP.replace(" ", "\n")]
    whole = [s[k]["deck"]["whole_cohort_rho_within_days"]["7"] for k in ("base", "prop")]
    cond = [s[k]["reliability_within_days"]["7"]["rho_age_conditional"] for k in ("base", "prop")]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2 - 0.01, whole, w, color=BASE, label="Reliability over all ages")
    b2 = ax.bar(x + w / 2 + 0.01, cond, w, color=PROP, label="Reliability among patients of the same age")
    bar_labels(ax, b1, lambda h: f"{h:.2f}", 0.02)
    bar_labels(ax, b2, lambda h: f"{h:.2f}", 0.02)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.5)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Reliability on repeat\nECGs within 7 days")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=1, fontsize=12)
    fig.tight_layout()
    save(fig, out, "d1_reliability")


def within_age(s, out):
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    bands = list(s["base"]["discrimination"]["within_age_auroc"])
    agesex = s["base"]["deck"]["age_sex"]["within_age_auroc"]
    ax.plot(bands, [agesex[b] for b in bands], color=THIRD, lw=2.2, marker="s", ms=9, ls="--", label="Age + sex")
    for key, col, mk, lab in (("base", BASE, "o", LABEL_BASE), ("prop", PROP, "D", LABEL_PROP)):
        v = [s[key]["discrimination"]["within_age_auroc"][b]["auroc"] for b in bands]
        ax.plot(bands, v, color=col, lw=2.2, marker=mk, ms=9, label=lab)
    ax.set_ylim(0.25, 0.9)
    ax.set_ylabel("AUROC within the age band")
    ax.set_xlabel("Age at first ECG (years)")
    ax.legend(loc="lower left", fontsize=12)
    fig.tight_layout()
    save(fig, out, "d1_within_age")


TRADE_ARMS = [("baseline", "Standard training", BASE, "o"), ("stable_ce", "Patient batches without the stability term", MUTED, "s"),
              ("mcdrop", "MC dropout", THIRD, "^"), ("cons", "Augmentation consistency", "#3B8C4A", "v"),
              ("contrast_ft", "Same-patient contrastive pretraining", "#7A4FB5", "P")]
TRADE_CURVE = ["stable_add_b0.1", "stable_add_b0.3", "stable_add_b1", "stable_add_b3"]


def point(res, tag):
    d = json.loads((res / "swing" / f"{tag}.json").read_text())
    return d["discrimination"]["first_ecg"]["auprc"], d["reliability_within_days"]["7"]["rho_age_conditional"]


def trade_off(res, out):
    """First-ECG AUPRC against the reliability within 7 days: each single-ECG arm, and the proposed objective at
    stability weights 0.1, 0.3, 1 and 3, as the mean of its five training seeds with their range; the proposed
    objective's weights are joined as a curve."""
    from stable_af.tables import seed_tags

    def seeds(base):
        pts = np.array([point(res, t) for t in seed_tags(base)])
        m = pts.mean(axis=0)
        err = ([[m[0] - pts[:, 0].min()], [pts[:, 0].max() - m[0]]], [[m[1] - pts[:, 1].min()], [pts[:, 1].max() - m[1]]])
        return m, err

    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    for base, label, col, mk in TRADE_ARMS:
        m, (xe, ye) = seeds(base)
        ax.errorbar(m[0], m[1], xerr=xe, yerr=ye, fmt=mk, color=col, ms=9, capsize=3, label=label)
    curve = []
    for i, base in enumerate(TRADE_CURVE):
        m, (xe, ye) = seeds(base)
        curve.append(m)
        ax.errorbar(m[0], m[1], xerr=xe, yerr=ye, fmt="D", color=PROP, ms=7, capsize=3,
                    label=LABEL_PROP + ", weights 0.1 to 3" if i == 0 else None)
        ax.annotate(base.replace("stable_add_b", ""), (m[0], m[1]), textcoords="offset points", xytext=(6, -14),
                    fontsize=10, color=PROP)
    curve = np.array(curve)
    ax.plot(curve[:, 0], curve[:, 1], color=PROP, lw=1.6, ls="--")
    ax.set_xlabel("First-ECG AUPRC")
    ax.set_ylabel("Reliability among patients of the same age,\nrepeat ECGs within 7 days")
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    save(fig, out, "trade_off")


def external(res, out):
    """First-ECG AUROC and AUPRC on ml4af and on MIMIC-IV-ECG, each cohort scored by one model per ECG (hypothesis 2
    of stable_af.external), and the reliability within 7 days on each cohort (on MIMIC the mean of the five fold
    models, so its two cohorts are not joined), for the proposed objective and standard training: the mean over the
    training seeds with their range."""
    e = json.loads((res / "mimic" / "external.json").read_text())
    h2 = e["hypothesis_2_transfer"]
    ml = json.loads((res / "compare_seeds" / "method_vs_baseline.json").read_text())["differences"]["rho_7"]
    mi = e["hypothesis_1_mimic"]["differences"]["rho_7"]
    panels = [("First-ECG AUROC", {"a": (h2["auroc_ml4af"]["a_per_seed"], h2["auroc_mimic"]["a_per_seed"]),
                                   "b": (h2["auroc_ml4af"]["b_per_seed"], h2["auroc_mimic"]["b_per_seed"])}),
              ("First-ECG AUPRC", {"a": (h2["auprc_ml4af"]["a_per_seed"], h2["auprc_mimic"]["a_per_seed"]),
                                   "b": (h2["auprc_ml4af"]["b_per_seed"], h2["auprc_mimic"]["b_per_seed"])}),
              ("Reliability among patients of the same age,\nrepeat ECGs within 7 days\n(MIMIC: mean of the five fold models)",
               {"a": (ml["a_per_seed"], mi["a_per_seed"]), "b": (ml["b_per_seed"], mi["b_per_seed"])})]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    x = np.arange(2)
    for j, (ax, (title, v)) in enumerate(zip(axes, panels)):
        for key, col, mk, lab, off in (("b", BASE, "o", LABEL_BASE, -0.08), ("a", PROP, "D", LABEL_PROP, 0.08)):
            pts = [np.asarray(c, dtype=float) for c in v[key]]
            m = np.array([p.mean() for p in pts])
            err = [m - np.array([p.min() for p in pts]), np.array([p.max() for p in pts]) - m]
            # The reliability levels of the two cohorts come from differently scored ECGs, so they are not joined.
            ax.errorbar(x + off, m, yerr=err, fmt=mk, color=col, ms=8, capsize=3, label=lab,
                        ls="-" if j < 2 else "none", lw=1.2)
        ax.set_xticks(x, ["ml4af", "MIMIC-IV-ECG"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, color=INK, fontsize=11 if j == 2 else 12)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="best", fontsize=10)
    fig.tight_layout()
    save(fig, out, "external")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    args = ap.parse_args(argv)
    res = Path(args.results)
    s = {k: json.loads((res / "swing" / f"{t}.json").read_text()) for k, t in RUNS.items()}
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for f in (repeat_density, flag_flips, variance, reliability, within_age):
        f(s, out)
    trade_off(res, out)
    if (res / "mimic" / "external.json").exists():
        external(res, out)
    print("figures:", sorted(p.name for p in out.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
