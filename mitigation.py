from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import shap
from xgboost import XGBClassifier

from detection import detect_sample, get_model_confidence, compute_sample_shap_vector


def evaluate_model_sample(sample: np.ndarray, model: XGBClassifier, explainer: shap.TreeExplainer) -> dict[str, Any]:
    model_vector = np.asarray(sample, dtype=float).reshape(-1)
    prediction = int(model.predict(model_vector.reshape(1, -1))[0])
    confidence, probabilities = get_model_confidence(model, model_vector)
    shap_vector = compute_sample_shap_vector(explainer, model_vector)
    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
        "sample_shap_vector": shap_vector,
    }


def apply_mitigation(
    model_sample: np.ndarray,
    detection_result: dict[str, Any],
    fallback_model: Optional[XGBClassifier],
    hard_reject_on_constraints: bool = False,
) -> dict[str, Any]:
    model_vector = np.asarray(model_sample, dtype=float).reshape(-1)
    if detection_result["constraint_trigger"] and hard_reject_on_constraints:
        return {
            "action": "reject",
            "final_prediction": None,
            "final_confidence": None,
            "final_probabilities": None,
        }

    if detection_result["adversarial_flag"] and fallback_model is not None:
        final_prediction = int(fallback_model.predict(model_vector.reshape(1, -1))[0])
        final_confidence, final_probabilities = get_model_confidence(fallback_model, model_vector)
        return {
            "action": "fallback",
            "final_prediction": final_prediction,
            "final_confidence": final_confidence,
            "final_probabilities": final_probabilities,
        }

    return {
        "action": "accept_base",
        "final_prediction": detection_result["prediction"],
        "final_confidence": detection_result["confidence"],
        "final_probabilities": detection_result["probabilities"],
    }


def run_single_pipeline(
    clean_model_sample: np.ndarray,
    attacked_model_sample: np.ndarray,
    base_model: XGBClassifier,
    fallback_model: Optional[XGBClassifier],
    explainer: shap.TreeExplainer,
    clean_shap_baseline: np.ndarray,
    policy: dict[str, Any],
    constraint_feature_names: Sequence[str],
    constraint_feature_ranges: dict[str, dict[str, float]],
    attacked_constraint_sample: Optional[np.ndarray] = None,
    true_label: Optional[int] = None,
    constraints: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    clean_eval = evaluate_model_sample(clean_model_sample, base_model, explainer)
    attacked_eval = detect_sample(
        model_sample=attacked_model_sample,
        base_model=base_model,
        explainer=explainer,
        clean_shap_baseline=clean_shap_baseline,
        shap_threshold=float(policy["shap_threshold"]),
        constraint_sample=attacked_constraint_sample,
        constraint_feature_names=constraint_feature_names,
        constraint_feature_ranges=constraint_feature_ranges,
        constraints=constraints,
        use_constraints=bool(policy["use_constraints"]),
        use_shap=bool(policy["use_shap"]),
        use_confidence=bool(policy["use_confidence"]),
        confidence_threshold=float(policy["confidence_threshold"]),
    )
    mitigation_result = apply_mitigation(
        model_sample=attacked_model_sample,
        detection_result=attacked_eval,
        fallback_model=fallback_model,
        hard_reject_on_constraints=bool(policy["hard_reject_on_constraints"]),
    )

    clean_prediction = clean_eval["prediction"]
    attacked_prediction = attacked_eval["prediction"]
    final_prediction = mitigation_result["final_prediction"]
    attack_changed_prediction = int(clean_prediction != attacked_prediction)

    clean_correct = None if true_label is None else int(clean_prediction == int(true_label))
    attacked_correct = None if true_label is None else int(attacked_prediction == int(true_label))
    final_correct = None
    if true_label is not None and final_prediction is not None:
        final_correct = int(int(final_prediction) == int(true_label))

    if true_label is None:
        attack_success = attack_changed_prediction
    else:
        attack_success = int(bool(clean_correct) and not bool(attacked_correct))

    perturbation = np.asarray(attacked_model_sample, dtype=float).reshape(-1) - np.asarray(clean_model_sample, dtype=float).reshape(-1)

    return {
        "clean": clean_eval,
        "attacked": attacked_eval,
        "mitigation": mitigation_result,
        "attack_changed_prediction": attack_changed_prediction,
        "attack_success": attack_success,
        "clean_correct": clean_correct,
        "attacked_correct": attacked_correct,
        "final_correct": final_correct,
        "perturbation_linf": float(np.max(np.abs(perturbation))),
        "perturbation_mean_abs": float(np.mean(np.abs(perturbation))),
    }
