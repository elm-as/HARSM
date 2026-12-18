"""Multinomial logistic regression and LightGBM activity classifiers."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.harsm_config import ModelConfig

MODEL_NAMES: tuple[str, ...] = ("logistic", "lightgbm")


def build_classifier(name: str, settings: ModelConfig):
    """Unfitted classifier by name."""
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=settings.logit_c, max_iter=settings.logit_max_iter))
    return lgb.LGBMClassifier(n_estimators=settings.n_estimators, learning_rate=settings.learning_rate,
                              colsample_bytree=settings.colsample_bytree, random_state=settings.random_state,
                              verbose=-1, n_jobs=4)


def fit_predict(train: tuple[pd.DataFrame, pd.Series], test_features: pd.DataFrame, spec: tuple[str, ModelConfig]) -> np.ndarray:
    """Fit on (features, activity) and predict the test windows; spec = (model name, settings).

    Arrays, not frames: LightGBM rejects the original names, which contain commas and brackets.
    """
    model = build_classifier(*spec)
    model.fit(train[0].to_numpy(), train[1].to_numpy())
    return model.predict(test_features.to_numpy())
