"""Contracts and exceptions for HARSM."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class HarsmDataError(ValueError):
    """Raised when the archive is missing or its files do not align."""


@dataclass(frozen=True)
class WindowRecords:
    """Feature windows with activity, subject, official split and order within the subject, plus the audit."""

    features: pd.DataFrame
    labels: pd.DataFrame
    audit: dict


@dataclass(frozen=True)
class HarsmEvaluationReport:
    """Scores per scheme and model, per-subject accuracy, the confusion matrix and the calibration curve."""

    scheme_df: pd.DataFrame
    subject_df: pd.DataFrame
    confusion_df: pd.DataFrame
    calibration_df: pd.DataFrame
