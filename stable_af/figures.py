"""Draw the Direction 1 figures of the ECG-AF FAIR concept note from measured results.

Each figure replaces a simulated one of the concept note with the same layout, drawn from the aggregates
of results/swing/<tag>.json (stable_af.swing). Standard training is the reproduced CNN (tag baseline);
the proposed objective is cross-entropy with patient batches plus the additive stability term
(tag stable_add_b0.3). Writes results/figures/d1_*.png.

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
    print("figures:", sorted(p.name for p in out.glob("d1_*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
