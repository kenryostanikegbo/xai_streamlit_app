from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def validate_input_columns(input_df: pd.DataFrame, feature_names: list[str]) -> None:
    missing = [column for column in feature_names if column not in input_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def preprocess_rows(input_df: pd.DataFrame, prepared: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    feature_names = list(prepared["feature_names"])
    selected_feature_names = list(prepared.get("selected_feature_names", feature_names))
    scaler = prepared["scaler"]
    selector = prepared.get("selector")

    validate_input_columns(input_df, feature_names)

    ordered_raw = input_df[feature_names].copy()
    scaled = scaler.transform(ordered_raw)

    if selector is not None:
        model_ready = selector.transform(scaled)
        view_df = ordered_raw[selected_feature_names].copy()
    else:
        model_ready = scaled
        view_df = ordered_raw.copy()

    return np.asarray(model_ready, dtype=np.float32), view_df


def inverse_model_samples(model_samples: np.ndarray, prepared: dict[str, Any]) -> pd.DataFrame:
    feature_names = list(prepared["feature_names"])
    selector = prepared.get("selector")
    if selector is not None:
        raise ValueError("Inverse transformation is not supported when a saved selector is active.")
    scaler = prepared["scaler"]
    raw_values = scaler.inverse_transform(np.asarray(model_samples, dtype=float))
    return pd.DataFrame(raw_values, columns=feature_names)
