"""Unit tests for HARSM: feature names, subject-grouped folds, calibration windows and the real archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.harsm_config import ARCHIVE_NAME
from src.core.harsm_contracts import WindowRecords
from src.evaluation.activity_evaluation import calibration_split, out_of_fold
from src.ingestion.window_loader import load_window_records, unique_feature_names

ARCHIVE = Path(__file__).resolve().parent.parent / "data" / "raw" / ARCHIVE_NAME


def test_repeated_feature_names_become_unique() -> None:
    names = unique_feature_names(pd.Series(["a", "b", "a", "a"]))
    assert names == ["a", "b", "a#2", "a#3"]


def test_calibration_takes_the_first_windows_of_test_subjects_only() -> None:
    labels = pd.DataFrame({"subject": [1, 1, 1, 2, 2, 2], "activity": [1, 1, 1, 1, 1, 1],
                           "split": ["test"] * 3 + ["train"] * 3})
    assert calibration_split(labels, 2).tolist() == [True, True, False, False, False, False]
    assert not calibration_split(labels, 0).any()


def test_grouped_folds_never_share_a_subject(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.evaluation import activity_evaluation
    seen = []

    def fake_fit_predict(train, test_features, spec):
        seen.append((set(train[0]["subject_copy"]), set(test_features["subject_copy"])))
        return np.ones(len(test_features), dtype=int)

    monkeypatch.setattr(activity_evaluation, "fit_predict", fake_fit_predict)
    subjects = np.repeat(np.arange(10), 6)
    records = WindowRecords(features=pd.DataFrame({"subject_copy": subjects}),
                            labels=pd.DataFrame({"activity": np.tile(np.arange(1, 7), 10), "subject": subjects}), audit={})
    out_of_fold(records, "grouped", ("logistic", None))
    assert len(seen) == 5 and all(not train & test for train, test in seen)


@pytest.mark.skipif(not ARCHIVE.exists(), reason="archive not downloaded")
def test_real_archive_shape_and_split() -> None:
    records = load_window_records(ARCHIVE)
    assert records.audit["windows"] == 10299 and records.audit["subjects"] == 30
    assert records.audit["train_subjects"] == 21 and records.audit["test_subjects"] == 9
    assert records.features.columns.is_unique
