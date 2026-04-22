from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import shap
import torch
from xgboost import XGBClassifier

from attacks import ProxyNN
from detection import choose_runtime_shap_threshold, compute_clean_shap_baseline
from utils import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_LABEL_COLUMN,
    ProjectPaths,
    compute_feature_ranges,
    get_project_paths,
    load_json,
    load_pickle,
    safe_exists,
)

POLICY_PRESETS: dict[str, dict[str, Any]] = {
    "SHAP_Fallback_Only": {
        "policy_name": "SHAP_Fallback_Only",
        "use_constraints": False,
        "use_shap": True,
        "use_confidence": False,
        "confidence_threshold": 0.6,
        "hard_reject_on_constraints": False,
    },
    "Constraints_And_SHAP_Fallback": {
        "policy_name": "Constraints_And_SHAP_Fallback",
        "use_constraints": True,
        "use_shap": True,
        "use_confidence": False,
        "confidence_threshold": 0.6,
        "hard_reject_on_constraints": False,
    },
    "Constraints_SHAP_And_Confidence": {
        "policy_name": "Constraints_SHAP_And_Confidence",
        "use_constraints": True,
        "use_shap": True,
        "use_confidence": True,
        "confidence_threshold": 0.6,
        "hard_reject_on_constraints": False,
    },
    "HardReject_Constraints_Else_Fallback": {
        "policy_name": "HardReject_Constraints_Else_Fallback",
        "use_constraints": True,
        "use_shap": True,
        "use_confidence": False,
        "confidence_threshold": 0.6,
        "hard_reject_on_constraints": True,
    },
}


@dataclass(frozen=True)
class ArtifactBundle:
    paths: ProjectPaths
    prepared: dict[str, Any]
    dataset: pd.DataFrame
    base_model: XGBClassifier
    fallback_model: Optional[XGBClassifier]
    proxy_model: torch.nn.Module
    proxy_config: dict[str, Any]
    shap_explainer: shap.TreeExplainer
    clean_shap_baseline: np.ndarray
    policy: dict[str, Any]
    raw_feature_names: list[str]
    model_feature_names: list[str]
    raw_feature_ranges: dict[str, dict[str, float]]
    model_feature_ranges: dict[str, dict[str, float]]
    label_column: Optional[str]
    class_names: list[str]
    supports_inverse_transform: bool


def load_xgb_model(model_path: Path) -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(str(model_path))
    return model


def load_proxy_model(model_path: Path, config_path: Path, device: Optional[str] = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    runtime_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = load_json(config_path)
    model = ProxyNN(
        input_dim=int(config["input_dim"]),
        num_classes=int(config["num_classes"]),
        hidden_dims=tuple(int(dim) for dim in config.get("hidden_dims", [128, 64])),
        dropout=float(config.get("dropout", 0.2)),
    ).to(runtime_device)
    checkpoint = torch.load(model_path, map_location=runtime_device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model, config


def infer_label_column(dataset: pd.DataFrame) -> Optional[str]:
    if DEFAULT_LABEL_COLUMN in dataset.columns:
        return DEFAULT_LABEL_COLUMN
    return None


def _load_detection_threshold_candidates(results_dir: Path) -> list[Any]:
    candidates: list[Any] = []
    for filename in ("detection_zoo.json", "detection_pgd.json", "detection_fgsm.json"):
        path = results_dir / filename
        if safe_exists(path):
            payload = load_json(path)
            candidates.append(payload.get("selected_threshold"))
    return candidates


def _ranked_policy_results_look_degenerate(results_dir: Path) -> bool:
    comparison_path = results_dir / "b4_policy_comparison.csv"
    if not safe_exists(comparison_path):
        return False
    try:
        policy_df = pd.read_csv(comparison_path)
    except Exception:
        return True
    if policy_df.empty:
        return True

    if "shap_trigger_rate" in policy_df.columns:
        shap_rates = pd.to_numeric(policy_df["shap_trigger_rate"], errors="coerce").fillna(0.0)
        if float(shap_rates.max()) <= 0.0:
            return True

    required_columns = {"policy_name", "dataset_name", "constraint_trigger_rate"}
    if required_columns.issubset(policy_df.columns):
        constraint_policy_names = [
            name for name, preset in POLICY_PRESETS.items() if bool(preset.get("use_constraints"))
        ]
        clean_mask = policy_df["dataset_name"].astype(str).str.casefold() == "clean"
        constraint_clean_rows = policy_df[clean_mask & policy_df["policy_name"].isin(constraint_policy_names)]
        if not constraint_clean_rows.empty:
            constraint_rates = pd.to_numeric(
                constraint_clean_rows["constraint_trigger_rate"], errors="coerce"
            ).fillna(0.0)
            if bool((constraint_rates >= 0.99).all()):
                return True

    return False


def load_policy_config(results_dir: Path) -> dict[str, Any]:
    default_policy = dict(POLICY_PRESETS["Constraints_And_SHAP_Fallback"])
    default_policy["shap_threshold"] = np.nan
    default_policy["shap_threshold_source"] = "pending_runtime_calibration"
    default_policy["shap_threshold_explicit"] = False
    default_policy["policy_source"] = "derived_defaults"

    ranked_path = results_dir / "b4_ranked_policies.csv"
    if safe_exists(ranked_path):
        if _ranked_policy_results_look_degenerate(results_dir):
            default_policy["policy_source"] = "derived_defaults_ignored_degenerate_b4"
        else:
            ranked = pd.read_csv(ranked_path)
            if not ranked.empty:
                policy_name = str(ranked.iloc[0]["policy_name"])
                preset = POLICY_PRESETS.get(policy_name)
                if preset:
                    default_policy.update(preset)
                else:
                    default_policy["policy_name"] = policy_name
                default_policy["policy_source"] = "b4_ranked_policies.csv"

    final_policy_path = results_dir / "final_policy_config.json"
    if safe_exists(final_policy_path):
        final_policy = load_json(final_policy_path)
        default_policy.update(final_policy)
        if "shap_threshold" in final_policy:
            default_policy["shap_threshold_explicit"] = True
        default_policy["policy_source"] = "final_policy_config.json"

    return default_policy


def load_artifacts(
    google_drive_root: Optional[Path | str] = None,
    dataset_filename: str = DEFAULT_DATASET_FILENAME,
) -> ArtifactBundle:
    paths = get_project_paths(google_drive_root=google_drive_root, dataset_filename=dataset_filename)
    fallback_model_candidates = [
        paths.model_dir / "robust_fallback_xgb_v2.json",
        paths.model_dir / "robust_fallback_xgb.json",
    ]
    fallback_model_path = next(
        (candidate for candidate in fallback_model_candidates if safe_exists(candidate)),
        fallback_model_candidates[0],
    )
    required_paths = {
        "prepared_data": paths.cache_dir / "prepared_data.pkl",
        "base_model": paths.model_dir / "xgb_model.json",
        "fallback_model": fallback_model_path,
        "proxy_model": paths.model_dir / "proxy_nn.pt",
        "proxy_config": paths.results_dir / "proxy_nn_config.json",
        "dataset": paths.dataset_path,
    }
    missing = [name for name, path in required_paths.items() if not safe_exists(path)]
    if missing:
        raise FileNotFoundError(f"Missing required artifact(s): {missing}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = load_pickle(required_paths["prepared_data"])

    dataset = pd.read_csv(required_paths["dataset"])
    base_model = load_xgb_model(required_paths["base_model"])
    fallback_model = load_xgb_model(required_paths["fallback_model"]) if safe_exists(required_paths["fallback_model"]) else None
    proxy_model, proxy_config = load_proxy_model(required_paths["proxy_model"], required_paths["proxy_config"])

    raw_feature_names = list(prepared["feature_names"])
    model_feature_names = list(prepared.get("selected_feature_names", raw_feature_names))
    label_encoder = prepared.get("label_encoder")
    class_names = list(getattr(label_encoder, "classes_", []))

    raw_feature_ranges = compute_feature_ranges(prepared["X_train"], raw_feature_names)
    model_feature_ranges = compute_feature_ranges(prepared["X_train_scaled"], model_feature_names)
    shap_explainer = shap.TreeExplainer(base_model)
    clean_shap_baseline = compute_clean_shap_baseline(shap_explainer, prepared["X_train_scaled"])
    label_column = infer_label_column(dataset)

    policy = load_policy_config(paths.results_dir)
    runtime_shap_threshold, threshold_source = choose_runtime_shap_threshold(
        threshold_candidates=_load_detection_threshold_candidates(paths.results_dir),
        explainer=shap_explainer,
        clean_samples=prepared["X_test_scaled"],
        clean_shap_baseline=clean_shap_baseline,
    )
    requested_threshold = policy.get("shap_threshold")
    threshold_is_explicit = bool(policy.get("shap_threshold_explicit"))
    if threshold_is_explicit and isinstance(requested_threshold, (int, float)) and np.isfinite(float(requested_threshold)):
        policy["shap_threshold"] = float(requested_threshold)
        policy["shap_threshold_source"] = "final_policy_config.json"
    else:
        policy["shap_threshold"] = float(runtime_shap_threshold)
        policy["shap_threshold_source"] = threshold_source
    policy.pop("shap_threshold_explicit", None)

    return ArtifactBundle(
        paths=paths,
        prepared=prepared,
        dataset=dataset,
        base_model=base_model,
        fallback_model=fallback_model,
        proxy_model=proxy_model,
        proxy_config=proxy_config,
        shap_explainer=shap_explainer,
        clean_shap_baseline=clean_shap_baseline,
        policy=policy,
        raw_feature_names=raw_feature_names,
        model_feature_names=model_feature_names,
        raw_feature_ranges=raw_feature_ranges,
        model_feature_ranges=model_feature_ranges,
        label_column=label_column,
        class_names=class_names,
        supports_inverse_transform=prepared.get("selector") is None and len(raw_feature_names) == len(model_feature_names),
    )
