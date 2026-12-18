"""Read the UCI HAR archive: 561 features per 2.56 s window, activity, subject and the official subject split."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.core.harsm_config import (ARCHIVE_ROOT, EXPECTED_FEATURES, EXPECTED_WINDOWS, INNER_ARCHIVE, SOURCE_URL,
                                   SPLITS)
from src.core.harsm_contracts import HarsmDataError, WindowRecords


def ensure_archive(archive_path: Path) -> Path:
    """Download the UCI zip once and keep the inner dataset archive it contains."""
    if archive_path.exists():
        return archive_path
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE_URL, timeout=300) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    archive_path.write_bytes(outer.read(INNER_ARCHIVE))
    return archive_path


def unique_feature_names(names: pd.Series) -> list[str]:
    """features.txt repeats some names (the bandsEnergy blocks of each axis): suffix repeats with their rank."""
    rank = names.groupby(names).cumcount()
    return [name if r == 0 else f"{name}#{r + 1}" for name, r in zip(names, rank)]


def _read_table(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    """Whitespace-separated table from the archive."""
    return pd.read_csv(io.BytesIO(archive.read(ARCHIVE_ROOT + member)), sep=r"\s+", header=None)


def read_split(archive: zipfile.ZipFile, split: str, names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features and labels of one official split."""
    features = _read_table(archive, f"{split}/X_{split}.txt")
    features.columns = names
    labels = pd.DataFrame({"activity": _read_table(archive, f"{split}/y_{split}.txt")[0],
                           "subject": _read_table(archive, f"{split}/subject_{split}.txt")[0], "split": split})
    return features, labels


def load_window_records(archive_path: Path) -> WindowRecords:
    """Both splits stacked, with the position of each window within its subject (file order is time order)."""
    with zipfile.ZipFile(ensure_archive(archive_path)) as archive:
        raw_names = _read_table(archive, "features.txt")[1]
        names = unique_feature_names(raw_names)
        parts = [read_split(archive, split, names) for split in SPLITS]
    features = pd.concat([p[0] for p in parts], ignore_index=True)
    labels = pd.concat([p[1] for p in parts], ignore_index=True)
    if features.shape != (EXPECTED_WINDOWS, EXPECTED_FEATURES):
        raise HarsmDataError(f"Unexpected shape {features.shape}")
    labels["position"] = labels.groupby("subject").cumcount()
    audit = {"windows": len(features), "features": features.shape[1], "subjects": int(labels["subject"].nunique()),
             "train_subjects": int(labels.loc[labels["split"] == "train", "subject"].nunique()),
             "test_subjects": int(labels.loc[labels["split"] == "test", "subject"].nunique()),
             "repeated_feature_names": int(raw_names.duplicated().sum()),
             "duplicate_windows": int(features.duplicated().sum()),
             "windows_per_subject_min": int(labels["subject"].value_counts().min()),
             "windows_per_subject_max": int(labels["subject"].value_counts().max())}
    return WindowRecords(features=features, labels=labels, audit=audit)
