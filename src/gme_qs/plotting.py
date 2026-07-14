"""Publication-quality plotting for the GME-QS experiments.

All figures are generated from terminal-produced CSV files.  The plotting
style requests Times New Roman.  On systems without that font (for example,
minimal Linux containers), Matplotlib falls back to Tinos, a metric-compatible
serif.  On macOS and Windows, the installed Times New Roman font is used.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Color-blind-safe editorial palette (Okabe-Ito inspired, slightly muted).
COLORS = {
    "blue": "#1F5A94",
    "teal": "#2A9D8F",
    "orange": "#E07A2D",
    "gold": "#D9A621",
    "purple": "#725A9A",
    "red": "#C44E52",
    "gray": "#6E7781",
    "light_gray": "#D8DEE6",
    "dark": "#25313C",
    "green": "#4C956C",
}


def configure_style() -> None:
    """Apply a compact IEEE-compatible visual style."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Tinos", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "figure.titlesize": 9.0,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def _scenario_label(row: pd.Series) -> str:
    sweep = str(row["Sweep"])
    value = float(row["Value"])
    if sweep == "JNR":
        return f"JNR {value:g}"
    if sweep == "K":
        return f"K {value:g}"
    if sweep == "J":
        return f"J {value:g}"
    if sweep == "Overlap":
        return rf"$\delta$ {value:.3f}"
    if sweep == "Mismatch":
        return rf"$\sigma_\phi$ {value:.2f}"
    return f"{sweep} {value:g}"


def _ordered_evaluation(eval_df: pd.DataFrame) -> pd.DataFrame:
    order = {"JNR": 0, "K": 1, "J": 2, "Overlap": 3, "Mismatch": 4}
    out = eval_df.copy()
    out["_order"] = out["Sweep"].map(order)
    out = out.sort_values(["_order", "Value"], kind="stable").reset_index(drop=True)
    out["Label"] = out.apply(_scenario_label, axis=1)
    return out


def plot_workflow(output_dir: Path) -> Path:
    """Create a single-column workflow diagram for the manuscript."""
    configure_style()
    fig, ax = plt.subplots(figsize=(3.25, 4.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        ("Secondary and target-free\nlearning data", COLORS["blue"], "#EAF1F8"),
        (
            "Whitening and spectral\nmulti-basin initialization",
            COLORS["teal"],
            "#E8F5F2",
        ),
        ("Multi-extremum directional\nprofile refinement", COLORS["purple"], "#F0EBF6"),
        (
            "Guarded nuisance codebook\nfit / quotient / conditioning gates",
            COLORS["orange"],
            "#FAF0E6",
        ),
        ("Null normalization and\nlearning-geometry gate", COLORS["teal"], "#E8F5F2"),
        (
            "Finite-grid robust threshold\nand quotient statistic",
            COLORS["blue"],
            "#EAF1F8",
        ),
        ("Target decision", COLORS["gray"], "#F0F1F2"),
    ]
    y_positions = np.linspace(0.91, 0.09, len(boxes))
    w, h = 0.83, 0.087
    for idx, ((text, edge, face), y) in enumerate(zip(boxes, y_positions, strict=True)):
        x = 0.5 - w / 2
        rect = FancyBboxPatch(
            (x, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=1.1,
            edgecolor=edge,
            facecolor=face,
        )
        ax.add_patch(rect)
        ax.text(
            0.5, y, text, ha="center", va="center", fontsize=7.2, color=COLORS["dark"]
        )
        if idx < len(boxes) - 1:
            next_y = y_positions[idx + 1]
            arrow = FancyArrowPatch(
                (0.5, y - h / 2 - 0.004),
                (0.5, next_y + h / 2 + 0.004),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.75,
                color=COLORS["gray"],
            )
            ax.add_patch(arrow)
    stem = output_dir / "fig1_gme_qs_workflow"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_margin(eval_df: pd.DataFrame, output_dir: Path) -> Path:
    configure_style()
    df = _ordered_evaluation(eval_df)
    x = np.arange(len(df))
    p = df["Pd"].to_numpy(float)
    p_ref = p - df["Margin"].to_numpy(float)
    n = df["Meval"].to_numpy(float)
    se = np.sqrt(p * (1 - p) / n + p_ref * (1 - p_ref) / n)
    ci = 1.96 * se

    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    bars = ax.bar(
        x,
        df["Margin"],
        width=0.72,
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.35,
        zorder=2,
    )
    ax.errorbar(
        x,
        df["Margin"],
        yerr=ci,
        fmt="none",
        ecolor=COLORS["dark"],
        elinewidth=0.7,
        capsize=1.8,
        capthick=0.7,
        zorder=3,
    )
    ax.axhline(0.0, color=COLORS["dark"], linewidth=0.8)
    ax.set_ylabel(r"$P_\mathrm{d}$ margin")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Label"], rotation=55, ha="right")
    ax.set_xlim(-0.8, len(df) - 0.2)
    ymin = min(-0.035, float((df["Margin"] - ci).min()) - 0.01)
    ymax = float((df["Margin"] + ci).max()) + 0.025
    ax.set_ylim(ymin, ymax)
    ax.yaxis.grid(
        True, color=COLORS["light_gray"], linewidth=0.55, alpha=0.75, zorder=0
    )

    for rect, margin in zip(bars, df["Margin"], strict=True):
        if margin < 0:
            rect.set_color(COLORS["red"])
    stem = output_dir / "fig2_detection_margin"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_three_way(
    eval_df: pd.DataFrame, all_df: pd.DataFrame, output_dir: Path
) -> Path:
    configure_style()
    df = _ordered_evaluation(eval_df)
    all_lookup = all_df.pivot_table(
        index="Scenario", columns="Method", values="Pd", aggfunc="first"
    )
    oracle = np.array([all_lookup.loc[s, "Oracle-QS"] for s in df["Scenario"]])
    comparison = df["Pd"].to_numpy(float) - df["Margin"].to_numpy(float)
    proposed = df["Pd"].to_numpy(float)
    x = np.arange(len(df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(3.45, 2.20))
    ax.bar(
        x - width,
        comparison,
        width,
        label="Strongest comparison",
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.3,
    )
    ax.bar(
        x,
        proposed,
        width,
        label="GME-QS",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.3,
    )
    ax.bar(
        x + width,
        oracle,
        width,
        label="Oracle-QS",
        color=COLORS["teal"],
        edgecolor="white",
        linewidth=0.3,
        hatch="//",
    )
    ax.set_ylabel(r"Detection probability, $P_\mathrm{d}$")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Label"], rotation=55, ha="right")
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(
        True, color=COLORS["light_gray"], linewidth=0.55, alpha=0.75, zorder=0
    )
    ax.legend(
        loc="upper left", ncol=1, frameon=False, handlelength=1.1, borderaxespad=0.2
    )
    stem = output_dir / "fig3_detection_probability"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_false_alarm(eval_df: pd.DataFrame, output_dir: Path) -> Path:
    configure_style()
    df = _ordered_evaluation(eval_df)
    x = np.arange(len(df))
    y = df["WorstPfa"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ax.plot(
        x,
        y,
        color=COLORS["purple"],
        marker="o",
        markersize=3.0,
        linewidth=1.15,
        markerfacecolor="white",
        markeredgewidth=0.8,
    )
    ax.axhline(
        0.01, color=COLORS["dark"], linestyle="--", linewidth=0.9, label="Nominal 0.01"
    )
    ax.axhline(
        0.015, color=COLORS["gray"], linestyle=":", linewidth=0.9, label="Audit 0.015"
    )
    ax.fill_between(x, 0, 0.015, color=COLORS["teal"], alpha=0.08)
    ax.set_ylabel(r"Empirical $P_\mathrm{fa}$")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Label"], rotation=55, ha="right")
    ax.set_ylim(0, max(0.017, y.max() + 0.002))
    ax.yaxis.grid(True, color=COLORS["light_gray"], linewidth=0.55, alpha=0.75)
    ax.legend(loc="upper right", frameon=False, ncol=2)
    stem = output_dir / "fig4_false_alarm_audit"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_frequency(eval_df: pd.DataFrame, output_dir: Path) -> Path:
    configure_style()
    ext_counts = Counter(eval_df["ExternalWinner"])
    branch_counts = Counter(eval_df["SelectedBranch"])
    ext = pd.Series(ext_counts).sort_values(ascending=True)
    branch = pd.Series(branch_counts).sort_values(ascending=True)

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.45), constrained_layout=True)
    axes[0].barh(
        ext.index, ext.values, color=COLORS["orange"], edgecolor="white", linewidth=0.3
    )
    axes[0].set_title("Strongest comparison method")
    axes[0].set_xlabel("Number of scenarios")
    axes[0].xaxis.grid(True, color=COLORS["light_gray"], linewidth=0.5, alpha=0.7)
    for y, v in enumerate(ext.values):
        axes[0].text(v + 0.08, y, str(int(v)), va="center", fontsize=7)

    branch_labels = {
        "Null-normalized core fusion": "Core fusion",
        "PCA-Protected-a0.001": "Target-protected PCA",
        "Geometry-Bridge-QC": "Geometry bridge",
        "Geometry-Shift-QC": "Shifted-perpendicular",
    }
    branch.index = [branch_labels.get(x, x) for x in branch.index]
    axes[1].barh(
        branch.index,
        branch.values,
        color=COLORS["teal"],
        edgecolor="white",
        linewidth=0.3,
    )
    axes[1].set_title("Selected GME-QS detector")
    axes[1].set_xlabel("Number of scenarios")
    axes[1].xaxis.grid(True, color=COLORS["light_gray"], linewidth=0.5, alpha=0.7)
    for y, v in enumerate(branch.values):
        axes[1].text(v + 0.08, y, str(int(v)), va="center", fontsize=7)
    for ax in axes:
        ax.set_xlim(0, max(max(ext.values), max(branch.values)) + 1.2)
    stem = output_dir / "fig5_method_frequency"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_ablation(ablation_df: pd.DataFrame, output_dir: Path) -> Path:
    configure_style()
    df = ablation_df.copy()
    name_map = {
        "Full GME-QS": "Full GME-QS",
        "A1: single-start nuisance search": "Single-start search",
        "A2: no quotient-preservation gate": "No quotient gate",
        "A3: parametric branch only": "Parametric only",
        "A4: no geometry gate (core fusion)": "No geometry gate",
        "A5: nominal-JNR calibration only": "Nominal-JNR threshold",
    }
    df["Label"] = df["Variant"].map(name_map).fillna(df["Variant"])
    order = [
        "Full GME-QS",
        "Single-start search",
        "No quotient gate",
        "Parametric only",
        "No geometry gate",
        "Nominal-JNR threshold",
    ]
    df = df.set_index("Label").loc[order].reset_index()
    x = np.arange(len(df))
    colors = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["purple"],
        COLORS["green"],
        COLORS["gray"],
        COLORS["red"],
    ]

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.65), constrained_layout=True)
    axes[0].bar(x, df["MeanPd"], color=colors, edgecolor="white", linewidth=0.35)
    axes[0].set_ylabel(r"Mean $P_\mathrm{d}$")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["Label"], rotation=48, ha="right")
    axes[0].set_ylim(0.45, 0.70)
    axes[0].yaxis.grid(True, color=COLORS["light_gray"], linewidth=0.5, alpha=0.7)

    axes[1].bar(x, df["WorstPfa"], color=colors, edgecolor="white", linewidth=0.35)
    axes[1].axhline(0.01, color=COLORS["dark"], linestyle="--", linewidth=0.8)
    axes[1].axhline(0.015, color=COLORS["gray"], linestyle=":", linewidth=0.8)
    axes[1].set_ylabel(r"Worst empirical $P_\mathrm{fa}$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["Label"], rotation=48, ha="right")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.007, 0.45)
    axes[1].yaxis.grid(
        True, which="both", color=COLORS["light_gray"], linewidth=0.5, alpha=0.7
    )
    stem = output_dir / "fig6_component_ablation"
    _save(fig, stem)
    return stem.with_suffix(".png")


def generate_all(results_root: Path, output_dir: Path) -> list[Path]:
    """Generate every manuscript figure from official terminal outputs."""
    eval_df = pd.read_csv(results_root / "evaluation" / "gme_qs_vs_external.csv")
    all_df = pd.read_csv(results_root / "evaluation" / "gme_qs_all_results.csv")
    ablation_df = pd.read_csv(results_root / "ablation" / "gme_qs_ablation_summary.csv")
    return [
        plot_workflow(output_dir),
        plot_margin(eval_df, output_dir),
        plot_three_way(eval_df, all_df, output_dir),
        plot_false_alarm(eval_df, output_dir),
        plot_frequency(eval_df, output_dir),
        plot_ablation(ablation_df, output_dir),
    ]
