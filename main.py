"""End-to-end CLI for HARSM: shuffled windows vs unseen subjects, per-subject accuracy, enrolment calibration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.harsm_config import HarsmPipelineConfig
from src.evaluation.activity_evaluation import build_harsm_evaluation_report
from src.ingestion.window_loader import load_window_records
from src.visualization.harsm_static_figures import FIGURE_FILES, render_harsm_figures


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows."""
    return json.loads(table.to_json(orient="records"))


def _kpis(report) -> dict:
    """Headline numbers."""
    scores = report.scheme_df.set_index(["model", "scheme"])["accuracy_pct"]
    calibration = report.calibration_df.set_index("windows_per_activity")["accuracy_pct"]
    return {"lightgbm_shuffled_accuracy": float(scores[("lightgbm", "Shuffled windows (5-fold)")]),
            "lightgbm_grouped_accuracy": float(scores[("lightgbm", "Grouped by subject (5-fold)")]),
            "logistic_grouped_accuracy": float(scores[("logistic", "Grouped by subject (5-fold)")]),
            "worst_test_subject_accuracy": float(report.subject_df["accuracy_pct"].min()),
            "calibration_0": float(calibration.iloc[0]), "calibration_5": float(calibration[5]),
            "calibration_20": float(calibration[20])}


def execute_harsm_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = HarsmPipelineConfig.create_default(root_dir)
    records = load_window_records(config.paths.archive_path)
    report = build_harsm_evaluation_report(records, config.model)
    results = {"audit": records.audit, "kpis": _kpis(report), "schemes": _records(report.scheme_df),
               "subjects": _records(report.subject_df), "confusion": _records(report.confusion_df.reset_index()),
               "calibration": _records(report.calibration_df)}
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_harsm_figures(report, config.paths.images_dir)
    return results


if __name__ == "__main__":
    output = execute_harsm_pipeline(Path(__file__).parent)
    print(json.dumps(output, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
