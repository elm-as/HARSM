"""Shuffled vs subject-grouped K-fold vs the official subject split, per-subject accuracy, confusion, calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, KFold

from src.core.harsm_config import ACTIVITIES, CALIBRATION_WINDOWS, N_FOLDS, ModelConfig
from src.core.harsm_contracts import HarsmEvaluationReport, WindowRecords
from src.modeling.activity_models import MODEL_NAMES, fit_predict

SCHEMES: dict[str, str] = {"shuffled": "Shuffled windows (5-fold)", "grouped": "Grouped by subject (5-fold)"}


def out_of_fold(records: WindowRecords, scheme: str, spec: tuple[str, ModelConfig]) -> np.ndarray:
    """Out-of-fold predictions with shuffled windows or whole subjects held out."""
    splitter = KFold(N_FOLDS, shuffle=True, random_state=0) if scheme == "shuffled" else GroupKFold(N_FOLDS)
    predicted = np.zeros(len(records.labels), dtype=int)
    y = records.labels["activity"]
    for train_idx, test_idx in splitter.split(records.features, y, groups=records.labels["subject"]):
        predicted[test_idx] = fit_predict((records.features.iloc[train_idx], y.iloc[train_idx]),
                                          records.features.iloc[test_idx], spec)
    return predicted


def official_predictions(records: WindowRecords, spec: tuple[str, ModelConfig]) -> tuple[np.ndarray, pd.Series]:
    """Train on the 21 official training subjects, predict the 9 test subjects."""
    is_test = records.labels["split"] == "test"
    y = records.labels["activity"]
    return fit_predict((records.features[~is_test], y[~is_test]), records.features[is_test], spec), is_test


def _score(actual: pd.Series, predicted: np.ndarray) -> tuple[float, float]:
    """Accuracy and macro F1, in percent."""
    return round(100 * accuracy_score(actual, predicted), 2), round(100 * f1_score(actual, predicted, average="macro"), 2)


def score_model(records: WindowRecords, name: str, settings: ModelConfig) -> tuple[list[dict], np.ndarray]:
    """Rows for the three schemes of one model, and its official-split predictions."""
    y = records.labels["activity"]
    rows = []
    for scheme, label in SCHEMES.items():
        accuracy, macro_f1 = _score(y, out_of_fold(records, scheme, (name, settings)))
        rows.append({"model": name, "scheme": label, "accuracy_pct": accuracy, "macro_f1_pct": macro_f1})
    predicted, is_test = official_predictions(records, (name, settings))
    accuracy, macro_f1 = _score(y[is_test], predicted)
    rows.append({"model": name, "scheme": "Official split (21 / 9 subjects)", "accuracy_pct": accuracy, "macro_f1_pct": macro_f1})
    return rows, predicted


def per_subject_accuracy(records: WindowRecords, predicted: np.ndarray) -> pd.DataFrame:
    """Accuracy of each official test subject."""
    test = records.labels[records.labels["split"] == "test"].assign(correct=predicted == records.labels.loc[
        records.labels["split"] == "test", "activity"].to_numpy())
    table = test.groupby("subject").agg(windows=("correct", "size"), accuracy_pct=("correct", "mean")).reset_index()
    return table.assign(accuracy_pct=(100 * table["accuracy_pct"]).round(1)).sort_values("accuracy_pct")


def confusion_table(records: WindowRecords, predicted: np.ndarray) -> pd.DataFrame:
    """Confusion counts on the official test split, rows = true activity."""
    actual = records.labels.loc[records.labels["split"] == "test", "activity"].map(ACTIVITIES).to_numpy()
    return pd.crosstab(pd.Series(actual, name="true"), pd.Series(pd.Series(predicted).map(ACTIVITIES).to_numpy(),
                                                                   name="predicted"))


def calibration_split(labels: pd.DataFrame, windows_per_activity: int) -> pd.Series:
    """True for the first k windows of each activity of each test subject: labelled at enrolment."""
    rank = labels.groupby(["subject", "activity"]).cumcount()
    return (labels["split"] == "test") & (rank < windows_per_activity)


def calibration_curve(records: WindowRecords, settings: ModelConfig) -> pd.DataFrame:
    """Accuracy on test subjects' remaining windows when k of their own windows per activity join the training set."""
    y, rows = records.labels["activity"], []
    remaining = calibration_split(records.labels, max(CALIBRATION_WINDOWS)) | (records.labels["split"] == "train")
    for k in CALIBRATION_WINDOWS:
        train = (records.labels["split"] == "train") | calibration_split(records.labels, k)
        predicted = fit_predict((records.features[train], y[train]), records.features[~remaining], ("logistic", settings))
        accuracy, macro_f1 = _score(y[~remaining], predicted)
        rows.append({"windows_per_activity": k, "labelled_seconds_per_activity": round(k * 1.28 + 1.28 * (k > 0), 1),
                     "accuracy_pct": accuracy, "macro_f1_pct": macro_f1})
    return pd.DataFrame(rows)


def build_harsm_evaluation_report(records: WindowRecords, settings: ModelConfig) -> HarsmEvaluationReport:
    """Run every evaluation; per-subject and confusion tables use the logistic model on the official split."""
    scheme_rows, official = [], {}
    for name in MODEL_NAMES:
        rows, official[name] = score_model(records, name, settings)
        scheme_rows += rows
    return HarsmEvaluationReport(scheme_df=pd.DataFrame(scheme_rows),
                                 subject_df=per_subject_accuracy(records, official["logistic"]),
                                 confusion_df=confusion_table(records, official["logistic"]),
                                 calibration_df=calibration_curve(records, settings))
