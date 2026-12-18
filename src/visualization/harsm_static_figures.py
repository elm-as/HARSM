"""Static figures for HARSM."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.harsm_contracts import HarsmEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("harsm_validation_schemes.png", "harsm_subject_accuracy.png", "harsm_calibration_curve.png")
COLORS = {"logistic": "#64748B", "lightgbm": "#0F766E"}


def _finish(axis, title: str) -> None:
    """Shared styling."""
    axis.set_title(title, loc="left", fontweight="bold", color="#111827", fontsize=10)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_validation_schemes(report: HarsmEvaluationReport) -> plt.Figure:
    """Error rate (100 - accuracy) per scheme and model."""
    table = report.scheme_df
    schemes = table["scheme"].unique().tolist()
    fig, axis = plt.subplots(figsize=(9, 4.2), facecolor="#F8FAFC")
    for offset, model in ((-0.2, "logistic"), (0.2, "lightgbm")):
        part = table[table["model"] == model].set_index("scheme").loc[schemes]
        bars = axis.bar([i + offset for i in range(len(schemes))], 100 - part["accuracy_pct"], width=0.38,
                        color=COLORS[model], label="Logistic regression" if model == "logistic" else "LightGBM")
        axis.bar_label(bars, fmt="%.1f%%", fontsize=8)
    axis.set_xticks(range(len(schemes)), schemes, fontsize=8)
    axis.set_ylabel("Error rate (%)")
    axis.legend(frameon=False, fontsize=8)
    _finish(axis, "Shuffled windows: under 1.5% errors. A new person: 4 to 6%")
    return fig


def plot_subject_accuracy(report: HarsmEvaluationReport) -> plt.Figure:
    """Accuracy of each official test subject."""
    table = report.subject_df
    fig, axis = plt.subplots(figsize=(8.5, 4.2), facecolor="#F8FAFC")
    colors = ["#BE123C" if v < 92 else "#0F766E" for v in table["accuracy_pct"]]
    bars = axis.bar(table["subject"].astype(str), table["accuracy_pct"], color=colors)
    axis.bar_label(bars, fmt="%.1f", fontsize=8)
    axis.set_ylim(75, 101)
    axis.set_xlabel("Test subject")
    axis.set_ylabel("Accuracy (%)")
    _finish(axis, "One average hides the users the model fails on")
    return fig


def plot_calibration_curve(report: HarsmEvaluationReport) -> plt.Figure:
    """Accuracy on new subjects against the number of their own labelled windows per activity."""
    table = report.calibration_df
    fig, axis = plt.subplots(figsize=(8.5, 4.2), facecolor="#F8FAFC")
    axis.plot(table["windows_per_activity"], table["accuracy_pct"], color="#0F766E", marker="o", linewidth=2)
    for row in table.itertuples():
        axis.annotate(f"{row.accuracy_pct:.1f}%", (row.windows_per_activity, row.accuracy_pct),
                      textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    axis.set_xlabel("Labelled windows of the new user per activity (2.56 s each, 50% overlap)")
    axis.set_ylabel("Accuracy on the user's other windows (%)")
    _finish(axis, "Adding the new user's first labelled windows barely moves accuracy (94.0% to 94.5%)")
    return fig


def render_harsm_figures(report: HarsmEvaluationReport, images_dir: Path) -> list[Path]:
    """Write the three figures."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_validation_schemes, plot_subject_accuracy, plot_calibration_curve)):
        fig = builder(report)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
