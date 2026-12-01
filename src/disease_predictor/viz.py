"""Static report figures (PNG). Palette: validated categorical slots 1-3, fixed order."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
# Colour follows the model family (entity), never its rank.
FAMILY_COLORS = {
    "logistic_regression": "#2a78d6",  # slot 1 blue
    "random_forest": "#eb6834",  # slot 2 orange
    "hist_gradient_boosting": "#1baf7a",  # slot 3 aqua
}
FAMILY_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Hist. Gradient Boosting",
}


def _style(ax, title: str, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def shap_importance_chart(importance: pd.Series, title: str, out: Path, top_n: int = 12) -> Path:
    """Horizontal bars of mean |SHAP| (single series -> one hue, no legend)."""
    data = importance.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(data) + 1.2))
    ax.barh(data.index, data.values, color=FAMILY_COLORS["logistic_regression"], height=0.6)
    for y, v in enumerate(data.values):
        ax.text(v, y, f"  {v:.3f}", va="center", fontsize=8, color=INK_2)
    _style(ax, title, "mean |SHAP value| (all classes)")
    ax.set_xlim(0, data.max() * 1.18)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def config_comparison_chart(runs: pd.DataFrame, score_col: str, title: str, out: Path) -> Path:
    """Dot plot of the selection score per configuration, coloured by family."""
    data = runs.sort_values(score_col)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(data) + 1.4))
    for fam in FAMILY_COLORS:  # fixed legend order, colour follows family
        part = data[data.family == fam]
        if part.empty:
            continue
        idx = [list(data.run_name).index(r) for r in part.run_name]
        ax.hlines(idx, data[score_col].min() - 0.02, part[score_col], color=GRID, linewidth=1.5, zorder=1)
        ax.scatter(
            part[score_col],
            idx,
            s=70,
            color=FAMILY_COLORS[fam],
            label=FAMILY_LABELS[fam],
            edgecolor=SURFACE,
            linewidth=2,
            zorder=3,
        )
    best = data.iloc[-1]
    ax.annotate(
        f"best  {best[score_col]:.3f}",
        (best[score_col], len(data) - 1),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=INK,
    )
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data.run_name)
    _style(ax, title, f"{score_col} (5-fold CV on train+val)")
    lo = data[score_col].min()
    ax.set_xlim(lo - 0.02, min(1.0, data[score_col].max()) + 0.04)
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# Server setups in the load test -> categorical slots 1-4 in fixed order.
SETUP_COLORS = {
    "1-worker-before-optimisation": "#2a78d6",
    "1-worker": "#eb6834",
    "1-worker-async": "#1baf7a",
    "4-workers-async": "#eda100",
}


def load_test_chart(results: dict, metric: str, title: str, xlabel: str, out: Path) -> Path:
    """Grouped horizontal bars: one group per scenario, one bar per server setup.

    ``metric`` is "throughput_rps" or "p95" (latency, ms). One measure per chart (no dual axis).
    """
    import numpy as np

    setups = [s for s in SETUP_COLORS if s in results]
    scenarios = list(results[setups[0]]["results"])
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(scenarios) + 1.6))
    h = 0.8 / len(setups)
    for i, setup in enumerate(setups):
        vals = [
            results[setup]["results"][sc]["throughput_rps"]
            if metric == "throughput_rps"
            else results[setup]["results"][sc]["latency_ms"][metric]
            for sc in scenarios
        ]
        ys = np.arange(len(scenarios)) + (i - (len(setups) - 1) / 2) * h
        ax.barh(ys, vals, height=h * 0.85, color=SETUP_COLORS[setup], label=setup)
        for y, v in zip(ys, vals, strict=True):
            ax.text(v, y, f" {v:,.0f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(scenarios)))
    ax.set_yticklabels([s.replace("_", " ") for s in scenarios])
    ax.invert_yaxis()
    _style(ax, title, xlabel)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=INK_2,
        title="server setup",
        title_fontsize=8,
    )
    fig.set_figheight(fig.get_figheight() + 0.8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
