from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from artifacts import ArtifactBundle, load_artifacts
from attacks import DEFAULT_ATTACK_PARAMS, generate_attack_samples
from detection import FEATURE_CONSTRAINTS, build_top_shap_dataframe
from mitigation import run_single_pipeline
from preprocess import inverse_model_samples, preprocess_rows
from utils import (
    build_probability_dataframe,
    choose_auto_indices,
    decode_prediction,
    encode_labels,
    parse_index_spec,
)

APP_TITLE = "Adversarial Network Intrusion Detection Demo"
APP_SUBTITLE = "Single-sample and batch simulation with FGSM/PGD attacks, SHAP drift detection, and fallback mitigation."


@st.cache_resource(show_spinner=False)
def load_app_state() -> ArtifactBundle:
    return load_artifacts()


def build_policy_controls(default_policy: dict[str, Any]) -> dict[str, Any]:
    default_shap_threshold = float(default_policy["shap_threshold"])
    shap_slider_max = max(1.0, round(max(default_shap_threshold * 1.5, default_shap_threshold + 0.25), 3))
    with st.sidebar:
        st.header("Runtime policy")
        st.caption(
            f"Default policy: `{default_policy['policy_name']}` from `{default_policy.get('policy_source', 'defaults')}`"
        )
        st.caption(
            f"SHAP threshold: `{default_shap_threshold:.4f}` from `{default_policy.get('shap_threshold_source', 'runtime')}`"
        )
        policy = {
            "policy_name": default_policy["policy_name"],
            "use_constraints": st.checkbox("Use constraints", value=bool(default_policy["use_constraints"])),
            "use_shap": st.checkbox("Use SHAP drift", value=bool(default_policy["use_shap"])),
            "use_confidence": st.checkbox("Use confidence routing", value=bool(default_policy["use_confidence"])),
            "confidence_threshold": st.slider(
                "Confidence threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(default_policy["confidence_threshold"]),
                step=0.01,
            ),
            "hard_reject_on_constraints": st.checkbox(
                "Hard reject on constraint violation",
                value=bool(default_policy["hard_reject_on_constraints"]),
            ),
            "shap_threshold": st.slider(
                "SHAP drift threshold",
                min_value=0.0,
                max_value=float(shap_slider_max),
                value=float(default_shap_threshold),
                step=0.005,
            ),
        }
    return policy


def build_attack_controls() -> tuple[str, dict[str, Any]]:
    with st.sidebar:
        st.header("Attack simulation")
        attack_type = st.selectbox("Attack type", ["None", "FGSM", "PGD"], index=1)
        params: dict[str, Any] = {}
        if attack_type == "FGSM":
            params["eps"] = st.slider("FGSM epsilon", min_value=0.01, max_value=0.3, value=0.2, step=0.01)
            params["batch_size"] = st.slider("FGSM batch size", min_value=1, max_value=256, value=64, step=1)
        elif attack_type == "PGD":
            params["eps"] = st.slider("PGD epsilon", min_value=0.01, max_value=0.3, value=0.2, step=0.01)
            params["eps_step"] = st.slider("PGD step size", min_value=0.005, max_value=0.05, value=0.02, step=0.005)
            params["max_iter"] = st.slider("PGD iterations", min_value=1, max_value=50, value=20, step=1)
            params["batch_size"] = st.slider("PGD batch size", min_value=1, max_value=256, value=64, step=1)
        default_params = DEFAULT_ATTACK_PARAMS.get(attack_type.upper(), {})
        merged_params = dict(default_params)
        merged_params.update(params)
    return attack_type, merged_params


def select_single_rows(dataset: pd.DataFrame) -> pd.DataFrame:
    selection_mode = st.radio("Sample source", ["Auto-select", "Choose row"], horizontal=True)
    if selection_mode == "Auto-select":
        seed = st.number_input("Auto-select seed", min_value=0, value=42, step=1)
        indices = choose_auto_indices(dataset.index, count=1, seed=int(seed))
    else:
        row_index = st.number_input(
            "Dataset row index",
            min_value=int(dataset.index.min()),
            max_value=int(dataset.index.max()),
            value=int(dataset.index.min()),
            step=1,
        )
        indices = [int(row_index)]
    return dataset.loc[indices].copy()


def select_batch_rows(dataset: pd.DataFrame) -> pd.DataFrame:
    selection_mode = st.radio("Sample source", ["Auto-select", "Choose rows"], horizontal=True)
    if selection_mode == "Auto-select":
        batch_size = st.slider("Batch size", min_value=2, max_value=min(512, len(dataset)), value=min(32, len(dataset)))
        seed = st.number_input("Auto-select seed", min_value=0, value=42, step=1)
        indices = choose_auto_indices(dataset.index, count=int(batch_size), seed=int(seed))
    else:
        row_spec = st.text_input("Row list or range", value="0-9", help="Examples: `5`, `1,5,9`, `10-20`")
        indices = parse_index_spec(row_spec, dataset.index)
        if len(indices) < 2:
            raise ValueError("Batch mode requires at least two row indices.")
    return dataset.loc[indices].copy()


def get_constraint_inputs(bundle: ArtifactBundle, attacked_model_samples: np.ndarray) -> tuple[np.ndarray | None, list[str], dict[str, dict[str, float]]]:
    if bundle.supports_inverse_transform:
        raw_df = inverse_model_samples(attacked_model_samples, bundle.prepared)
        return raw_df.to_numpy(dtype=float), bundle.raw_feature_names, bundle.raw_feature_ranges
    return None, bundle.raw_feature_names, bundle.raw_feature_ranges


def flatten_batch_results(
    selected_rows: pd.DataFrame,
    pipeline_results: list[dict[str, Any]],
    bundle: ArtifactBundle,
    attack_type: str,
) -> pd.DataFrame:
    label_encoder = bundle.prepared.get("label_encoder")
    records: list[dict[str, Any]] = []
    for row_index, (_, raw_row), result in zip(selected_rows.index.tolist(), selected_rows.iterrows(), pipeline_results):
        true_label = raw_row.get(bundle.label_column) if bundle.label_column else None
        records.append(
            {
                "dataset_index": int(row_index),
                "true_label": true_label,
                "clean_prediction": decode_prediction(result["clean"]["prediction"], label_encoder),
                "clean_confidence": result["clean"]["confidence"],
                "attacked_prediction": decode_prediction(result["attacked"]["prediction"], label_encoder),
                "attacked_confidence": result["attacked"]["confidence"],
                "final_prediction": decode_prediction(result["mitigation"]["final_prediction"], label_encoder),
                "final_confidence": result["mitigation"]["final_confidence"],
                "action": result["mitigation"]["action"],
                "attack_type": attack_type,
                "attack_changed_prediction": result["attack_changed_prediction"],
                "attack_success": result["attack_success"],
                "adversarial_flag": result["attacked"]["adversarial_flag"],
                "shap_drift_score": result["attacked"]["shap_drift_score"],
                "constraints_available": result["attacked"]["constraints_available"],
                "constraint_trigger": result["attacked"]["constraint_trigger"],
                "shap_trigger": result["attacked"]["shap_trigger"],
                "confidence_trigger": result["attacked"]["confidence_trigger"],
                "num_constraint_violations": result["attacked"]["num_constraint_violations"],
                "clean_correct": result["clean_correct"],
                "attacked_correct": result["attacked_correct"],
                "final_correct": result["final_correct"],
                "perturbation_linf": result["perturbation_linf"],
                "perturbation_mean_abs": result["perturbation_mean_abs"],
            }
        )
    return pd.DataFrame(records)


def summarize_batch_results(results_df: pd.DataFrame) -> dict[str, float | int]:
    summary: dict[str, float | int] = {
        "rows_processed": int(len(results_df)),
        "attack_successes": int(results_df["attack_success"].fillna(0).astype(int).sum()),
        "detections": int(results_df["adversarial_flag"].fillna(0).astype(int).sum()),
        "fallbacks": int((results_df["action"] == "fallback").sum()),
        "rejections": int((results_df["action"] == "reject").sum()),
    }
    for column, key in (
        ("clean_correct", "clean_accuracy"),
        ("attacked_correct", "attacked_accuracy"),
        ("final_correct", "mitigated_accuracy"),
    ):
        valid = results_df[column].dropna()
        if not valid.empty:
            summary[key] = float(valid.astype(float).mean())
    return summary


def display_probability_table(probabilities: np.ndarray | None, bundle: ArtifactBundle, header: str) -> None:
    if probabilities is None:
        st.info("No probability output available for this branch.")
        return
    probs_df = build_probability_dataframe(probabilities, bundle.prepared.get("label_encoder"))
    st.subheader(header)
    st.dataframe(probs_df, use_container_width=True, hide_index=True)
    st.bar_chart(probs_df.set_index("class")[["probability"]])


def display_single_results(
    bundle: ArtifactBundle,
    selected_row: pd.DataFrame,
    pipeline_result: dict[str, Any],
    attack_type: str,
    attack_metadata: dict[str, Any],
    attacked_raw_df: pd.DataFrame | None,
) -> None:
    label_encoder = bundle.prepared.get("label_encoder")
    raw_row = selected_row.iloc[0]
    row_index = int(selected_row.index[0])
    true_label = raw_row.get(bundle.label_column) if bundle.label_column else None

    st.subheader("Selected sample")
    info_columns = st.columns(3)
    info_columns[0].metric("Row index", row_index)
    info_columns[1].metric("True label", str(true_label) if true_label is not None else "Unavailable")
    info_columns[2].metric("Attack type", attack_type)

    clean_tab, attack_tab, mitigation_tab = st.tabs(
        ["Clean sample result", "Attacked sample result", "Detection + mitigation"]
    )

    with clean_tab:
        metrics = st.columns(3)
        metrics[0].metric("Clean prediction", decode_prediction(pipeline_result["clean"]["prediction"], label_encoder))
        metrics[1].metric("Clean confidence", f"{pipeline_result['clean']['confidence']:.4f}")
        metrics[2].metric("Clean correct", "Yes" if pipeline_result["clean_correct"] else "No")
        st.caption("Raw feature values")
        st.dataframe(selected_row[bundle.raw_feature_names], use_container_width=True, hide_index=True)
        clean_shap_df = build_top_shap_dataframe(
            pipeline_result["clean"]["sample_shap_vector"],
            bundle.model_feature_names,
            top_k=10,
        )
        st.subheader("Top clean SHAP contributors")
        st.dataframe(clean_shap_df, use_container_width=True, hide_index=True)
        st.bar_chart(clean_shap_df.set_index("feature")[["shap_value"]])
        display_probability_table(pipeline_result["clean"]["probabilities"], bundle, "Clean class probabilities")

    with attack_tab:
        metrics = st.columns(5)
        metrics[0].metric("Attacked prediction", decode_prediction(pipeline_result["attacked"]["prediction"], label_encoder))
        metrics[1].metric("Attacked confidence", f"{pipeline_result['attacked']['confidence']:.4f}")
        metrics[2].metric("Prediction changed", "Yes" if pipeline_result["attack_changed_prediction"] else "No")
        metrics[3].metric("Attack success", "Yes" if pipeline_result["attack_success"] else "No")
        metrics[4].metric("L-inf perturbation", f"{pipeline_result['perturbation_linf']:.4f}")
        st.caption(f"Attack generation time: {attack_metadata.get('elapsed_seconds', 0.0):.2f}s")

        if attacked_raw_df is not None:
            attacked_compare = pd.DataFrame(
                {
                    "feature": bundle.raw_feature_names,
                    "clean_value": selected_row.iloc[0][bundle.raw_feature_names].to_numpy(dtype=float),
                    "attacked_value": attacked_raw_df.iloc[0][bundle.raw_feature_names].to_numpy(dtype=float),
                }
            )
            attacked_compare["delta"] = attacked_compare["attacked_value"] - attacked_compare["clean_value"]
            attacked_compare = attacked_compare.reindex(
                attacked_compare["delta"].abs().sort_values(ascending=False).index
            )
            st.subheader("Approximate attacked raw values")
            st.dataframe(attacked_compare, use_container_width=True, hide_index=True)

        attacked_shap_df = build_top_shap_dataframe(
            pipeline_result["attacked"]["sample_shap_vector"],
            bundle.model_feature_names,
            top_k=10,
        )
        st.subheader("Top attacked SHAP contributors")
        st.dataframe(attacked_shap_df, use_container_width=True, hide_index=True)
        st.bar_chart(attacked_shap_df.set_index("feature")[["shap_value"]])
        display_probability_table(pipeline_result["attacked"]["probabilities"], bundle, "Attacked class probabilities")

    with mitigation_tab:
        metrics = st.columns(5)
        metrics[0].metric("Adversarial flag", "Yes" if pipeline_result["attacked"]["adversarial_flag"] else "No")
        metrics[1].metric("SHAP drift score", f"{pipeline_result['attacked']['shap_drift_score']:.4f}")
        metrics[2].metric("Constraint violations", pipeline_result["attacked"]["num_constraint_violations"])
        metrics[3].metric("Action", pipeline_result["mitigation"]["action"])
        metrics[4].metric(
            "Final prediction",
            decode_prediction(pipeline_result["mitigation"]["final_prediction"], label_encoder),
        )

        confidence_columns = st.columns(2)
        confidence_columns[0].metric(
            "Final confidence",
            "N/A"
            if pipeline_result["mitigation"]["final_confidence"] is None
            else f"{pipeline_result['mitigation']['final_confidence']:.4f}",
        )
        confidence_columns[1].metric(
            "Final correct",
            "N/A" if pipeline_result["final_correct"] is None else ("Yes" if pipeline_result["final_correct"] else "No"),
        )

        st.subheader("Trigger breakdown")
        trigger_df = pd.DataFrame(
            {
                "trigger": ["Constraint", "SHAP", "Confidence"],
                "activated": [
                    pipeline_result["attacked"]["constraint_trigger"],
                    pipeline_result["attacked"]["shap_trigger"],
                    pipeline_result["attacked"]["confidence_trigger"],
                ],
            }
        )
        st.dataframe(trigger_df, use_container_width=True, hide_index=True)
        if not pipeline_result["attacked"].get("constraints_available", 1):
            st.info("Constraint validation was skipped because raw-space attacked features were unavailable.")

        with st.expander("Constraint violations", expanded=True):
            if pipeline_result["attacked"]["constraint_violations"]:
                st.dataframe(
                    pd.DataFrame(
                        pipeline_result["attacked"]["constraint_violations"],
                        columns=["feature", "issue"],
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("No constraint violations were detected for the attacked sample.")

        display_probability_table(
            pipeline_result["mitigation"]["final_probabilities"],
            bundle,
            "Final class probabilities",
        )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    try:
        bundle = load_app_state()
    except Exception as exc:
        st.error(f"Failed to load app artifacts: {exc}")
        st.stop()

    st.sidebar.header("Dataset and mode")
    mode = st.sidebar.radio("Analysis mode", ["Single", "Batch"], horizontal=True)
    policy = build_policy_controls(bundle.policy)
    attack_type, attack_params = build_attack_controls()

    with st.expander("Dataset preview", expanded=False):
        preview_columns = bundle.raw_feature_names + ([bundle.label_column] if bundle.label_column else [])
        st.dataframe(bundle.dataset[preview_columns].head(10), use_container_width=True)

    st.subheader(f"{mode} mode")
    try:
        selected_rows = select_single_rows(bundle.dataset) if mode == "Single" else select_batch_rows(bundle.dataset)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.dataframe(selected_rows.head(20), use_container_width=True)

    if st.button("Run analysis", type="primary"):
        clean_model_samples, _ = preprocess_rows(selected_rows, bundle.prepared)
        attacked_model_samples, attack_metadata = generate_attack_samples(
            attack_name=attack_type,
            proxy_model=bundle.proxy_model,
            X_source=clean_model_samples,
            attack_params=attack_params if attack_type != "None" else None,
        )

        attacked_constraint_values, constraint_feature_names, constraint_feature_ranges = get_constraint_inputs(
            bundle,
            attacked_model_samples,
        )
        attacked_raw_df = None
        if bundle.supports_inverse_transform:
            attacked_raw_df = pd.DataFrame(attacked_constraint_values, columns=bundle.raw_feature_names)

        label_encoder = bundle.prepared.get("label_encoder")
        if bundle.label_column:
            true_labels = encode_labels(selected_rows[bundle.label_column].tolist(), label_encoder)
        else:
            true_labels = [None] * len(selected_rows)

        pipeline_results: list[dict[str, Any]] = []
        for idx in range(len(selected_rows)):
            true_label = None if bundle.label_column is None else int(true_labels[idx])
            constraint_sample = None if attacked_constraint_values is None else attacked_constraint_values[idx]
            pipeline_results.append(
                run_single_pipeline(
                    clean_model_sample=clean_model_samples[idx],
                    attacked_model_sample=attacked_model_samples[idx],
                    base_model=bundle.base_model,
                    fallback_model=bundle.fallback_model,
                    explainer=bundle.shap_explainer,
                    clean_shap_baseline=bundle.clean_shap_baseline,
                    policy=policy,
                    constraint_feature_names=constraint_feature_names,
                    constraint_feature_ranges=constraint_feature_ranges,
                    attacked_constraint_sample=constraint_sample,
                    true_label=true_label,
                    constraints=FEATURE_CONSTRAINTS,
                )
            )

        st.session_state["analysis_output"] = {
            "mode": mode,
            "selected_rows": selected_rows,
            "pipeline_results": pipeline_results,
            "attack_type": attack_type,
            "attack_metadata": attack_metadata,
            "attacked_raw_df": attacked_raw_df,
        }

    payload = st.session_state.get("analysis_output")
    if not payload or payload["mode"] != mode:
        return

    if mode == "Single":
        display_single_results(
            bundle=bundle,
            selected_row=payload["selected_rows"],
            pipeline_result=payload["pipeline_results"][0],
            attack_type=payload["attack_type"],
            attack_metadata=payload["attack_metadata"],
            attacked_raw_df=payload["attacked_raw_df"],
        )
        return

    results_df = flatten_batch_results(
        selected_rows=payload["selected_rows"],
        pipeline_results=payload["pipeline_results"],
        bundle=bundle,
        attack_type=payload["attack_type"],
    )
    summary = summarize_batch_results(results_df)

    metric_columns = st.columns(6)
    metric_columns[0].metric("Rows processed", summary["rows_processed"])
    metric_columns[1].metric("Attack successes", summary["attack_successes"])
    metric_columns[2].metric("Detections", summary["detections"])
    metric_columns[3].metric("Fallbacks", summary["fallbacks"])
    metric_columns[4].metric("Rejections", summary["rejections"])
    metric_columns[5].metric(
        "Mitigated accuracy",
        "N/A" if "mitigated_accuracy" not in summary else f"{summary['mitigated_accuracy']:.4f}",
    )

    if "clean_accuracy" in summary or "attacked_accuracy" in summary:
        more_metrics = st.columns(2)
        more_metrics[0].metric(
            "Clean accuracy",
            "N/A" if "clean_accuracy" not in summary else f"{summary['clean_accuracy']:.4f}",
        )
        more_metrics[1].metric(
            "Attacked accuracy",
            "N/A" if "attacked_accuracy" not in summary else f"{summary['attacked_accuracy']:.4f}",
        )

    st.subheader("Batch results")
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download batch results as CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="xai_streamlit_batch_results.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
