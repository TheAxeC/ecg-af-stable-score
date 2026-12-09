"""Draw the five manuscript figures from the five-seed results.

Every value is read from the aggregates in results/: results/compare_seeds/<a>_vs_<b>.json (levels, paired
differences and intervals over patients and training seeds, stable_af.compare_seeds), results/swing/<tag>.json of
each training seed (pair densities and the trade-off points, stable_af.swing) and results/mimic/external.json
(stable_af.external). Writes vector PDFs to results/figures/paper/, which the manuscript includes from
manuscript/figures/.

    fig1_agreement            pair density (mean over the five seeds), reliability by age band, flag flips
    fig2_reliability_variance reliability over all ages and age-conditional, the four variance shares
    fig3_trade_off            first-ECG AUPRC against reliability: each arm and the weight curve
    fig4_comparisons          paired differences, proposed objective minus each comparator
    fig5_external             ml4af and MIMIC-IV-ECG: AUROC, AUPRC and reliability

    python -m stable_af.paper_figures <results_dir>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable

from stable_af.tables import seed_tags

STANDARD = "#0077BB"
PROPOSED = "#EE7733"
MARGIN = "#CC3311"
INK = "#000000"
MUTED = "#4D4D4D"
GRID = "#DDDDDD"
ARM_COLOURS = {"stable_ce": "#555555", "mcdrop": "#009988", "cons": "#33BBEE", "contrast_ft": "#AA3377"}
LABEL_STANDARD = "Standard training"
LABEL_PROPOSED = "Proposed objective"
METHOD = "stable_add_b0.3"
BANDS = ["18-49", "50-59", "60-69", "70-79", "80+"]
BAND_TICKS = ["18-49", "50-59", "60-69", "70-79", "80 and\nabove"]
PAGE_WIDTH = 7.09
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
TRADE_ARMS = [("baseline", "Standard training", STANDARD, "o"),
              ("stable_ce", "Patient batches without the stability term", ARM_COLOURS["stable_ce"], "s"),
              ("mcdrop", "MC dropout", ARM_COLOURS["mcdrop"], "^"),
              ("cons", "Augmentation consistency", ARM_COLOURS["cons"], "v"),
              ("contrast_ft", "Same-patient contrastive pretraining", ARM_COLOURS["contrast_ft"], "P")]
TRADE_CURVE = ["stable_add_b0.1", "stable_add_b0.3", "stable_add_b1", "stable_add_b3"]
VARIANCE_PARTS = [("age", "Between age bands"),
                  ("between_patients", "Between patients of\nthe same age band"),
                  ("within_growing", "Within patient, growing\nwith time between ECGs"),
                  ("within_short", "Within patient,\nshort-interval variation")]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.labelcolor": INK, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "figure.dpi": 150,
})


def load(path):
    return json.loads(Path(path).read_text())


def panel_label(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, f"{letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left",
            color=INK)


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.03, facecolor="white", dpi=200)
    plt.close(fig)


def level(sec, key, side):
    """Level of one arm and its 95% interval over patients and training seeds; side 'a' is the proposed objective,
    'b' standard training."""
    e = sec[key]
    return e[side], e[f"{side}_ci95"]


def mean_density(res, base):
    """Pair-density grid of pairs within 7 days, the mean over the training seeds of one setting."""
    decks = [load(res / "swing" / f"{t}.json")["deck"]["pair_density"] for t in seed_tags(base)]
    grid = {d["grid"] for d in decks}
    if len(grid) != 1:
        raise ValueError(f"{base}: seeds disagree on the density grid")
    return np.mean([np.array(d["counts_both_orders"], dtype=float) for d in decks], axis=0), decks[0]


def density_panel(fig, ax, h, d, colour, dark, title, vmax):
    h = np.where(h >= d["min_cell"], h, np.nan)
    cmap = LinearSegmentedColormap.from_list("arm", ["#FFFFFF", colour, dark])
    cmap.set_bad("white")
    edges = np.linspace(0, 100, d["grid"] + 1)
    im = ax.pcolormesh(edges, edges, np.ma.masked_invalid(h.T), cmap=cmap,
                       norm=LogNorm(vmin=d["min_cell"], vmax=vmax), edgecolors="face", linewidth=0)
    ax.set_aspect("equal")
    ax.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Risk percentile, one ECG of the pair")
    ax.set_ylabel("Risk percentile, other ECG of the pair")
    ax.set_title(title, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.08)
    cb = fig.colorbar(im, cax=cax)
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000) if t <= vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:,}" for t in ticks])
    cb.minorticks_off()
    cb.set_label("Pairs per cell, mean over seeds", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_linewidth(0.5)


def paired_bars(ax, groups, values, intervals, fmt, scale=1.0, label_pad=0.02):
    x = np.arange(len(groups))
    w = 0.38
    for off, side, col, hatch in ((-1, "b", STANDARD, None), (1, "a", PROPOSED, "////")):
        v = np.array([values[side][g] for g in groups]) * scale
        ci = np.array([intervals[side][g] for g in groups], dtype=float) * scale
        err = [v - ci[:, 0], ci[:, 1] - v]
        bars = ax.bar(x + off * w / 2, v, w * 0.95, color=col, hatch=hatch, edgecolor="white", linewidth=0.0,
                      yerr=err, error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
        for r, val, hi in zip(bars, v, ci[:, 1]):
            ax.text(r.get_x() + r.get_width() / 2, hi + label_pad, fmt.format(val), ha="center", va="bottom",
                    fontsize=7, rotation=90 if scale == 1.0 else 0, color=INK)
    return x


def legend_handles():
    return [Patch(facecolor=STANDARD, label=LABEL_STANDARD),
            Patch(facecolor=PROPOSED, hatch="////", edgecolor="white", label=LABEL_PROPOSED)]


def fig1_agreement(res, out):
    sec = load(res / "compare_seeds" / "method_vs_baseline.json")["secondary"]
    hb, db = mean_density(res, "baseline")
    ha, da = mean_density(res, METHOD)
    vmax = max(np.nanmax(hb), np.nanmax(ha))
    fig = plt.figure(figsize=(PAGE_WIDTH, 6.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.82], wspace=0.42, hspace=0.42, left=0.09, right=0.97,
                          top=0.96, bottom=0.09)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    density_panel(fig, ax_a, hb, db, STANDARD, "#002A4A", LABEL_STANDARD, vmax)
    density_panel(fig, ax_b, ha, da, PROPOSED, "#3A1F0A", LABEL_PROPOSED, vmax)

    vals = {s: {b: level(sec, f"rho_7_band_{b}", s)[0] for b in BANDS} for s in "ab"}
    cis = {s: {b: level(sec, f"rho_7_band_{b}", s)[1] for b in BANDS} for s in "ab"}
    x = paired_bars(ax_c, BANDS, vals, cis, "{:.2f}")
    ax_c.set_xticks(x, BAND_TICKS)
    ax_c.set_xlabel("Age band of the earlier ECG of the pair (years)")
    ax_c.set_ylabel("Age-conditional reliability\nwithin 7 days")
    ax_c.set_ylim(0, 1.0)
    ax_c.set_yticks(np.arange(0, 1.01, 0.2))
    ax_c.yaxis.grid(True, color=GRID, lw=0.6)
    ax_c.set_axisbelow(True)

    windows = ["1", "7", "30"]
    vals = {s: {w: level(sec, f"flip_{w}", s)[0] for w in windows} for s in "ab"}
    cis = {s: {w: level(sec, f"flip_{w}", s)[1] for w in windows} for s in "ab"}
    x = paired_bars(ax_d, windows, vals, cis, "{:.1f}", scale=100.0, label_pad=0.4)
    ax_d.set_xticks(x, ["Within 1 day", "Within 7 days", "Within 30 days"])
    ax_d.set_xlabel("Time between the two ECGs of the pair")
    ax_d.set_ylabel("Pairs whose flag flips (%)")
    ax_d.set_ylim(0, 20)
    ax_d.set_yticks(range(0, 21, 5))
    ax_d.yaxis.grid(True, color=GRID, lw=0.6)
    ax_d.set_axisbelow(True)
    fig.legend(handles=legend_handles(), loc="center", bbox_to_anchor=(0.53, 0.505), ncols=2, handlelength=1.6,
               columnspacing=2.0, fontsize=8.5)
    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")):
        panel_label(ax, letter, x=-0.22, y=1.03)
    save(fig, out, "fig1_agreement")


def fig2_reliability_variance(res, out):
    d = load(res / "compare_seeds" / "method_vs_baseline.json")
    sec, rho7 = d["secondary"], d["differences"]["rho_7"]
    fig = plt.figure(figsize=(PAGE_WIDTH, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.82, 1.2], wspace=0.75, left=0.09, right=0.98, top=0.9,
                          bottom=0.36)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    x = np.arange(2)
    w = 0.38
    for off, side, col, lab, hatch in ((-1, "b", STANDARD, LABEL_STANDARD, None),
                                      (1, "a", PROPOSED, LABEL_PROPOSED, "////")):
        all_ages, (lo, hi) = level(sec, "rho_all_ages_7", side)
        per_seed = np.array(rho7[f"{side}_per_seed"], dtype=float)
        v = [all_ages, rho7[side]]
        bars = ax_a.bar(x + off * w / 2, v, w * 0.95, color=col, label=lab, hatch=hatch, edgecolor="white",
                        linewidth=0.0)
        # Over all ages: 95% interval over patients and seeds. Age-conditional: the range over the five seeds.
        ax_a.errorbar(x[0] + off * w / 2, v[0], yerr=[[v[0] - lo], [hi - v[0]]], fmt="none", ecolor=INK,
                      elinewidth=0.8, capsize=2, capthick=0.8)
        ax_a.errorbar(x[1] + off * w / 2, v[1], yerr=[[v[1] - per_seed.min()], [per_seed.max() - v[1]]],
                      fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8)
        for r, val, top in zip(bars, v, [hi, per_seed.max()]):
            ax_a.text(r.get_x() + r.get_width() / 2, top + 0.015, f"{val:.3f}", ha="center", va="bottom",
                      fontsize=7.5, color=INK)
    ax_a.set_xticks(x, ["Over all ages", "Age-conditional"])
    ax_a.set_ylabel("Reliability on pairs within 7 days")
    ax_a.set_ylim(0, 1.0)
    ax_a.set_yticks(np.arange(0, 1.01, 0.2))
    ax_a.yaxis.grid(True, color=GRID, lw=0.6)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=1, handlelength=1.6)

    yy = np.arange(len(VARIANCE_PARTS))
    hh = 0.38
    for off, side, col, hatch in ((-1, "b", STANDARD, None), (1, "a", PROPOSED, "////")):
        v, lo_err, hi_err = [], [], []
        for key, _ in VARIANCE_PARTS:
            share, (lo, hi) = level(sec, f"variance_share_{key}", side)
            v.append(100 * share)
            lo_err.append(100 * (share - lo))
            hi_err.append(100 * (hi - share))
        bars = ax_b.barh(yy + off * hh / 2, v, hh * 0.95, color=col, hatch=hatch, edgecolor="white", linewidth=0.0,
                         xerr=[lo_err, hi_err], error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
        for r, val, he in zip(bars, v, hi_err):
            ax_b.text(val + he + 1.0, r.get_y() + r.get_height() / 2, f"{val:.0f}%", ha="left", va="center",
                      fontsize=7.5, color=INK)
    ax_b.set_yticks(yy, [lab for _, lab in VARIANCE_PARTS])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 75)
    ax_b.set_xticks(range(0, 71, 10))
    ax_b.set_xlabel("Share of the variance of the scores\nof pairs within 7 days (%)")
    ax_b.xaxis.grid(True, color=GRID, lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.tick_params(axis="y", length=0)
    panel_label(ax_a, "a", x=-0.3, y=1.03)
    panel_label(ax_b, "b", x=-0.55, y=1.03)
    save(fig, out, "fig2_reliability_variance")


def trade_point(res, tag):
    d = load(res / "swing" / f"{tag}.json")
    return d["discrimination"]["first_ecg"]["auprc"], d["reliability_within_days"]["7"]["rho_age_conditional"]


def seed_mean_range(res, base):
    pts = np.array([trade_point(res, t) for t in seed_tags(base)])
    m = pts.mean(axis=0)
    xe = [[m[0] - pts[:, 0].min()], [pts[:, 0].max() - m[0]]]
    ye = [[m[1] - pts[:, 1].min()], [pts[:, 1].max() - m[1]]]
    return m, xe, ye


def fig3_trade_off(res, out):
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH * 0.72, 3.9))
    for base, label, col, mk in TRADE_ARMS:
        m, xe, ye = seed_mean_range(res, base)
        ax.errorbar(m[0], m[1], xerr=xe, yerr=ye, fmt=mk, color=col, ms=5.5, capsize=2, elinewidth=0.9,
                    label=label)
    curve = []
    for i, base in enumerate(TRADE_CURVE):
        m, xe, ye = seed_mean_range(res, base)
        curve.append(m)
        ax.errorbar(m[0], m[1], xerr=xe, yerr=ye, fmt="D", color=PROPOSED, ms=5, capsize=2, elinewidth=0.9,
                    label=f"{LABEL_PROPOSED}, weights 0.1 to 3" if i == 0 else None)
        ax.annotate(base.replace("stable_add_b", ""), (m[0], m[1]), textcoords="offset points", xytext=(4, 5),
                    fontsize=7.5, color=PROPOSED)
    curve = np.array(curve)
    ax.plot(curve[:, 0], curve[:, 1], color=PROPOSED, lw=1.1, ls="--")
    ax.set_xlabel("First-ECG AUPRC")
    ax.set_ylabel("Age-conditional reliability within 7 days")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7.5, handlelength=1.4)
    save(fig, out, "fig3_trade_off")


def fig4_comparisons(res, out):
    files = [(load(res / "compare_seeds" / f"{name}.json"), label) for name, label in COMPARISONS]
    ni = files[0][0]["non_inferiority"]
    panels = [("rho_7", "Age-conditional reliability\nwithin 7 days", (-0.15, 0.16), np.arange(-0.1, 0.151, 0.1)),
              ("auroc", "First-ECG AUROC", (-0.04, 0.04), np.array([-0.03, 0.0, 0.03])),
              ("auprc", "First-ECG AUPRC", (-0.04, 0.04), np.array([-0.03, 0.0, 0.03]))]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 3.6), sharey=True)
    fig.subplots_adjust(left=0.30, right=0.98, top=0.88, bottom=0.14, wspace=0.16)
    y = np.arange(len(files))
    for ax, (key, xlabel, lim, ticks), letter in zip(axes, panels, "abc"):
        for i, (d, _) in enumerate(files):
            r = d["differences"][key]
            lo, hi = r["ci95"]
            ax.errorbar(r["difference"], i, xerr=[[r["difference"] - lo], [hi - r["difference"]]], fmt="o",
                        color=INK, ms=3.4, capsize=2, elinewidth=0.9, capthick=0.9)
        ax.axvline(0, color=MUTED, lw=0.8)
        if key in ni:
            ax.axvline(-ni[key]["margin"], color=MARGIN, lw=1.0, ls="--")
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+.2f}" if abs(t) > 1e-9 else "0" for t in ticks])
        ax.set_title(xlabel, color=INK)
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(len(files) - 0.5, -0.6)
        ax.tick_params(axis="y", length=0)
        panel_label(ax, letter, x=-0.08, y=1.1)
    axes[0].set_yticks(y, [label for _, label in files])
    fig.supxlabel("Proposed objective minus arm", x=0.64, y=0.02, fontsize=9)
    save(fig, out, "fig4_comparisons")


def fig5_external(res, out):
    e = load(res / "mimic" / "external.json")
    h2 = e["hypothesis_2_transfer"]
    ml = load(res / "compare_seeds" / "method_vs_baseline.json")["differences"]["rho_7"]
    mi = e["hypothesis_1_mimic"]["differences"]["rho_7"]
    panels = [("First-ECG AUROC", {s: (h2["auroc_ml4af"][f"{s}_per_seed"], h2["auroc_mimic"][f"{s}_per_seed"]) for s in "ab"}),
              ("First-ECG AUPRC", {s: (h2["auprc_ml4af"][f"{s}_per_seed"], h2["auprc_mimic"][f"{s}_per_seed"]) for s in "ab"}),
              ("Age-conditional reliability\nwithin 7 days",
               {s: (ml[f"{s}_per_seed"], mi[f"{s}_per_seed"]) for s in "ab"})]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 2.9))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.2, wspace=0.42)
    x = np.arange(2)
    for j, (ax, (title, v)) in enumerate(zip(axes, panels)):
        for side, col, mk, lab, off in (("b", STANDARD, "o", LABEL_STANDARD, -0.08),
                                        ("a", PROPOSED, "D", LABEL_PROPOSED, 0.08)):
            pts = [np.asarray(p, dtype=float) for p in v[side]]
            m = np.array([p.mean() for p in pts])
            err = [m - np.array([p.min() for p in pts]), np.array([p.max() for p in pts]) - m]
            # Reliability on MIMIC-IV-ECG is computed on the mean of the five fold models, so the two cohorts are
            # different kinds of score there and are not joined.
            ax.errorbar(x + off, m, yerr=err, fmt=mk, color=col, ms=4.5, capsize=2, elinewidth=0.9, label=lab,
                        ls="-" if j < 2 else "none", lw=1.0)
        ax.set_xticks(x, ["ml4af", "MIMIC-IV-ECG"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        panel_label(ax, "abc"[j], x=-0.3, y=1.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.02))
    save(fig, out, "fig5_external")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    args = ap.parse_args(argv)
    res = Path(args.results)
    out = res / "figures" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig1_agreement, fig2_reliability_variance, fig3_trade_off, fig4_comparisons):
        f(res, out)
    if (res / "mimic" / "external.json").exists():
        fig5_external(res, out)
    print("paper figures:", sorted(p.name for p in out.glob("*.pdf")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
