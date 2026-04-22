from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

FEATURE_CONSTRAINTS: dict[str, dict[str, Any]] = {
    "Number": {"min": 0.0},
    "HTTP": {"binary": True},
    "HTTPS": {"binary": True},
    "urg_count": {"min": 0.0},
    "rst_count": {"min": 0.0},
    "ack_count": {"min": 0.0},
    "syn_count": {"min": 0.0},
    "fin_count": {"min": 0.0},
    "Duration": {"min": 0.0},
    "Header_Length": {"min": 0.0},
}


def get_model_confidence(model: XGBClassifier, sample: np.ndarray) -> tuple[float, np.ndarray]:
    probabilities = np.asarray(model.predict_proba(np.asarray(sample).reshape(1, -1))[0], dtype=float)
    return float(np.max(probabilities)), probabilities


def compute_clean_shap_baseline(explainer: shap.TreeExplainer, X_background: np.ndarray, max_samples: int = 200) -> np.ndarray:
    shap_values = explainer.shap_values(np.asarray(X_background)[: min(max_samples, len(X_background))])
    if isinstance(shap_values, list):
        array = np.stack([np.asarray(values) for values in shap_values], axis=0)
        array = np.mean(array, axis=0)
        return np.asarray(np.mean(array, axis=0), dtype=float)
    array = np.asarray(shap_values)
    if array.ndim == 3:
        array = array.mean(axis=2)
    return np.asarray(np.mean(array, axis=0), dtype=float)


def compute_sample_shap_vector(explainer: shap.TreeExplainer, sample: np.ndarray) -> np.ndarray:
    shap_values = explainer.shap_values(np.asarray(sample).reshape(1, -1))
    if isinstance(shap_values, list):
        array = np.stack([np.asarray(values) for values in shap_values], axis=0)
        array = np.mean(array, axis=0)
        return np.asarray(array[0], dtype=float)
    array = np.asarray(shap_values)
    if array.ndim == 3:
        return np.asarray(array[0].mean(axis=1), dtype=float)
    return np.asarray(array[0], dtype=float)


def compute_sample_shap_drift_score(
    explainer: shap.TreeExplainer, sample: np.ndarray, clean_shap_baseline: np.ndarray
) -> tuple[float, np.ndarray]:
    sample_shap_vector = compute_sample_shap_vector(explainer, sample)
    drift_score = float(np.mean(np.abs(sample_shap_vector - clean_shap_baseline)))
    return drift_score, sample_shap_vector


def sanitize_threshold_candidates(thresholds: Sequence[Any]) -> np.ndarray:
    finite_values: list[float] = []
    for threshold in thresholds:
        try:
            scalar = float(threshold)
        except (TypeError, ValueError):
            continue
        if np.isfinite(scalar):
            finite_values.append(scalar)
    return np.asarray(finite_values, dtype=float)


def compute_shap_drift_scores(
    explainer: shap.TreeExplainer,
    samples: np.ndarray,
    clean_shap_baseline: np.ndarray,
    max_samples: Optional[int] = None,
) -> np.ndarray:
    sample_matrix = np.asarray(samples, dtype=float)
    if sample_matrix.ndim == 1:
        sample_matrix = sample_matrix.reshape(1, -1)
    if max_samples is not None:
        sample_matrix = sample_matrix[: min(int(max_samples), len(sample_matrix))]
    scores = np.empty(len(sample_matrix), dtype=float)
    for idx, sample in enumerate(sample_matrix):
        score, _ = compute_sample_shap_drift_score(explainer, sample, clean_shap_baseline)
        scores[idx] = score
    return scores


def calibrate_shap_threshold_from_clean(
    explainer: shap.TreeExplainer,
    clean_samples: np.ndarray,
    clean_shap_baseline: np.ndarray,
    percentile: float = 99.0,
    max_samples: int = 512,
    minimum_threshold: float = 1e-6,
) -> float:
    scores = compute_shap_drift_scores(
        explainer=explainer,
        samples=clean_samples,
        clean_shap_baseline=clean_shap_baseline,
        max_samples=max_samples,
    )
    if scores.size == 0:
        raise ValueError("Cannot calibrate a SHAP threshold from an empty clean sample set.")
    bounded_percentile = float(np.clip(percentile, 0.0, 100.0))
    calibrated = float(np.percentile(scores, bounded_percentile))
    return max(calibrated, float(minimum_threshold))


def choose_runtime_shap_threshold(
    threshold_candidates: Sequence[Any],
    explainer: shap.TreeExplainer,
    clean_samples: np.ndarray,
    clean_shap_baseline: np.ndarray,
    clean_percentile: float = 99.0,
    max_clean_samples: int = 512,
    prefer_clean_calibration: bool = True,
) -> tuple[float, str]:
    if prefer_clean_calibration:
        calibrated = calibrate_shap_threshold_from_clean(
            explainer=explainer,
            clean_samples=clean_samples,
            clean_shap_baseline=clean_shap_baseline,
            percentile=clean_percentile,
            max_samples=max_clean_samples,
        )
        return calibrated, f"clean_{clean_percentile:g}pct_calibration"
    finite_thresholds = sanitize_threshold_candidates(threshold_candidates)
    if finite_thresholds.size > 0:
        return float(np.median(finite_thresholds)), "detection_threshold_median"
    calibrated = calibrate_shap_threshold_from_clean(
        explainer=explainer,
        clean_samples=clean_samples,
        clean_shap_baseline=clean_shap_baseline,
        percentile=clean_percentile,
        max_samples=max_clean_samples,
    )
    return calibrated, f"clean_{clean_percentile:g}pct_calibration"


def validate_sample(
    sample: np.ndarray,
    feature_names: Sequence[str],
    feature_ranges: dict[str, dict[str, float]],
    constraints: dict[str, dict[str, Any]],
) -> list[tuple[str, str]]:
    values = np.asarray(sample, dtype=float).reshape(-1)
    violations: list[tuple[str, str]] = []
    for idx, feature_name in enumerate(feature_names):
        value = float(values[idx])
        rule = constraints.get(str(feature_name), {})
        stats = feature_ranges.get(str(feature_name), {})

        if "min" in rule and value < float(rule["min"]):
            violations.append((str(feature_name), "below_minimum"))

        if rule.get("binary") and not np.isclose(value, 0.0, atol=1e-3) and not np.isclose(value, 1.0, atol=1e-3):
            violations.append((str(feature_name), "not_binary"))

        std = float(stats.get("std", 0.0))
        mean = float(stats.get("mean", 0.0))
        if std > 0 and abs(value - mean) > 3.0 * std:
            violations.append((str(feature_name), "extreme_outlier"))
    return violations


def get_constraint_violation_summary(
    sample: np.ndarray,
    feature_names: Sequence[str],
    feature_ranges: dict[str, dict[str, float]],
    constraints: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations = validate_sample(sample, feature_names, feature_ranges, constraints)
    return {
        "violations": violations,
        "num_violations": len(violations),
        "has_violation": int(bool(violations)),
    }


def detect_sample(
    model_sample: np.ndarray,
    base_model: XGBClassifier,
    explainer: shap.TreeExplainer,
    clean_shap_baseline: np.ndarray,
    shap_threshold: float,
    constraint_sample: Optional[np.ndarray],
    constraint_feature_names: Sequence[str],
    constraint_feature_ranges: dict[str, dict[str, float]],
    constraints: Optional[dict[str, dict[str, Any]]] = None,
    use_constraints: bool = True,
    use_shap: bool = True,
    use_confidence: bool = False,
    confidence_threshold: float = 0.6,
) -> dict[str, Any]:
    active_constraints = constraints or FEATURE_CONSTRAINTS
    model_vector = np.asarray(model_sample, dtype=float).reshape(-1)

    prediction = int(base_model.predict(model_vector.reshape(1, -1))[0])
    confidence, probabilities = get_model_confidence(base_model, model_vector)
    shap_drift_score, sample_shap_vector = compute_sample_shap_drift_score(explainer, model_vector, clean_shap_baseline)
    constraints_available = constraint_sample is not None
    if constraints_available:
        constraint_vector = np.asarray(constraint_sample, dtype=float).reshape(-1)
        constraint_info = get_constraint_violation_summary(
            constraint_vector,
            feature_names=constraint_feature_names,
            feature_ranges=constraint_feature_ranges,
            constraints=active_constraints,
        )
    else:
        constraint_info = {
            "violations": [],
            "num_violations": 0,
            "has_violation": 0,
        }

    constraint_trigger = int(use_constraints and constraints_available and bool(constraint_info["has_violation"]))
    shap_trigger = int(use_shap and shap_drift_score >= float(shap_threshold))
    confidence_trigger = int(use_confidence and confidence < float(confidence_threshold))
    adversarial_flag = int(bool(constraint_trigger or shap_trigger or confidence_trigger))

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
        "sample_shap_vector": sample_shap_vector,
        "shap_drift_score": float(shap_drift_score),
        "constraint_violations": constraint_info["violations"],
        "num_constraint_violations": int(constraint_info["num_violations"]),
        "constraints_available": int(constraints_available),
        "constraint_trigger": constraint_trigger,
        "shap_trigger": shap_trigger,
        "confidence_trigger": confidence_trigger,
        "adversarial_flag": adversarial_flag,
    }


def build_top_shap_dataframe(sample_shap_vector: np.ndarray, feature_names: Sequence[str], top_k: int = 10) -> pd.DataFrame:
    shap_values = np.asarray(sample_shap_vector, dtype=float)
    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "shap_value": shap_values,
            "abs_shap": np.abs(shap_values),
        }
    )
    return frame.sort_values("abs_shap", ascending=False).head(int(top_k)).reset_index(drop=True)
