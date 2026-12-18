"""Frozen configuration for HARSM: source archive, activities, validation settings and paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SOURCE_URL: str = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
INNER_ARCHIVE: str = "UCI HAR Dataset.zip"
ARCHIVE_NAME: str = "uci_har_dataset.zip"
ARCHIVE_ROOT: str = "UCI HAR Dataset/"
SPLITS: tuple[str, ...] = ("train", "test")
EXPECTED_WINDOWS: int = 10299
EXPECTED_FEATURES: int = 561
ACTIVITIES: dict[int, str] = {1: "walking", 2: "upstairs", 3: "downstairs", 4: "sitting", 5: "standing", 6: "lying"}
N_FOLDS: int = 5
CALIBRATION_WINDOWS: tuple[int, ...] = (0, 2, 5, 10, 20)


@dataclass(frozen=True)
class ModelConfig:
    """Logistic regression and LightGBM settings."""

    logit_c: float = 1.0
    logit_max_iter: int = 3000
    n_estimators: int = 200
    learning_rate: float = 0.1
    colsample_bytree: float = 0.3
    random_state: int = 0


@dataclass(frozen=True)
class HarsmPathConfig:
    """Raw archive and outputs."""

    project_root: Path
    archive_path: Path
    artifacts_dir: Path
    results_json_path: Path
    images_dir: Path


@dataclass(frozen=True)
class HarsmPipelineConfig:
    """Master immutable configuration."""

    paths: HarsmPathConfig
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def create_default(cls, root_dir: Path) -> HarsmPipelineConfig:
        """Default paths anchored at the project root."""
        root = root_dir.resolve()
        paths = HarsmPathConfig(project_root=root, archive_path=root / "data" / "raw" / ARCHIVE_NAME,
                                artifacts_dir=root / "artifacts", results_json_path=root / "artifacts" / "results.json",
                                images_dir=root / "images")
        return cls(paths=paths)
