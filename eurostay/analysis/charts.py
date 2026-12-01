"""Chart functions with one consistent, readable style.

Design choices:
- One colour (blue) for single-series charts: colour shouldn't suggest
  differences that aren't in the data.
- Diverging charts (above/below a reference) use blue for positive and red
  for negative, with a grey zero line.
- Light gridlines, no box around the plot, values written next to the bars,
  so the reader doesn't have to estimate from the axis.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window (works on servers and in Docker)
import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#2a78d6"
RED = "#e34948"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": INK_2,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def histogram(values: pd.Series, path: Path, title: str, xlabel: str, bins) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(values.dropna(), bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.axvline(values.median(), color=INK, linewidth=1.5, linestyle="--")
    ax.annotate(f"median {values.median():g}", xy=(values.median(), ax.get_ylim()[1] * 0.95),
                xytext=(-6, 0), textcoords="offset points", ha="right", color=INK, fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel="Number of reviews")
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return _save(fig, path)


def bar_h(df: pd.DataFrame, label: str, value: str, path: Path, title: str, xlabel: str,
          fmt: str = "{:,.0f}") -> Path:
    """Horizontal bars, largest at the top, with the value printed at each bar end."""
    df = df.sort_values(value)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(df) + 1.2))
    bars = ax.barh(df[label].astype(str), df[value], color=BLUE, height=0.72, edgecolor=SURFACE, linewidth=2)
    ax.bar_label(bars, labels=[fmt.format(v) for v in df[value]], padding=4, color=INK_2, fontsize=9)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    return _save(fig, path)


def diverging_bar_h(df: pd.DataFrame, label: str, value: str, path: Path, title: str, xlabel: str,
                    fmt: str = "{:+.2f}", mark_col: str | None = None, note: str | None = None) -> Path:
    """Bars left (red, negative) or right (blue, positive) of zero.

    mark_col: optional True/False column; rows marked True get a "*" after their value.
    note: optional footnote under the chart (e.g. explaining the "*").
    """
    df = df.sort_values(value)
    colors = [BLUE if v >= 0 else RED for v in df[value]]
    marks = df[mark_col] if mark_col else [False] * len(df)
    labels = [fmt.format(v) + (" *" if m else "") for v, m in zip(df[value], marks, strict=False)]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(df) + 1.2))
    bars = ax.barh(df[label].astype(str), df[value], color=colors, height=0.72, edgecolor=SURFACE, linewidth=2)
    ax.bar_label(bars, labels=labels, padding=4, color=INK_2, fontsize=9)
    if note:
        fig.text(0.01, -0.02, note, color=MUTED, fontsize=8.5, ha="left", va="top")
    ax.axvline(0, color=AXIS, linewidth=1.2)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)
    return _save(fig, path)


SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # fixed order: blue, orange, aqua


def curves(series: dict[str, tuple], path: Path, title: str, xlabel: str, ylabel: str,
           baseline: float | None = None) -> Path:
    """Up to 3 lines (e.g. precision-recall curves), each labelled at its end and in a legend."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for color, (name, (x, y)) in zip(SERIES, series.items(), strict=False):
        ax.plot(x, y, color=color, linewidth=2, label=name)
    if baseline is not None:
        ax.axhline(baseline, color=MUTED, linewidth=1, linestyle="--")
        ax.annotate(f"random guess ({baseline:.0%})", xy=(0.99, baseline), xytext=(0, 4),
                    textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, loc="upper right")
    return _save(fig, path)


def predicted_vs_actual(actual, predicted, path: Path, title: str) -> Path:
    """Each dot is one test listing. Perfect predictions would sit on the diagonal."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, predicted, s=8, color=BLUE, alpha=0.25, linewidths=0)
    low, high = 40, 2000
    ax.plot([low, high], [low, high], color=INK, linewidth=1.2, linestyle="--")
    ax.annotate("perfect prediction", xy=(high * 0.55, high * 0.75), rotation=45, color=INK_2,
                fontsize=9, ha="center")
    ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high), title=title,
           xlabel="Actual price (EUR, log scale)", ylabel="Predicted price (EUR, log scale)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"€{v:,.0f}"))
    return _save(fig, path)


def line(df: pd.DataFrame, x: str, y: str, path: Path, title: str, xlabel: str, ylabel: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df[x].astype(str), df[y], color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2)
    first, last = df.iloc[0], df.iloc[-1]
    for row, align in ((first, "left"), (last, "right")):
        ax.annotate(f"{row[y]:,.0f}", xy=(str(row[x]), row[y]), xytext=(0, 10),
                    textcoords="offset points", ha=align, color=INK_2, fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, df[y].max() * 1.15)  # headroom so labels don't hit the title
    return _save(fig, path)
