from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_PROJECT_NAME = "XAI_Colab_Project"
DEFAULT_DATASET_FILENAME = "balanced_DDOS_streamlined.csv"
DEFAULT_DATASETS_DIR_NAME = "Datasets (1)"
DEFAULT_LABEL_COLUMN = "label"


@dataclass(frozen=True)
class ProjectPaths:
    google_drive_root: Path
    project_root: Path
    dataset_path: Path
    model_dir: Path
    cache_dir: Path
    results_dir: Path


def _looks_like_project_root(path: Path) -> bool:
    return (
        path.exists()
        and (path / "models").exists()
        and (path / "cache").exists()
        and (path / "results").exists()
    )


def resolve_local_project_root(project_name: str = DEFAULT_PROJECT_NAME) -> Path | None:
    env_project_root = os.getenv("XAI_PROJECT_ROOT")
    if env_project_root:
        candidate = Path(env_project_root).expanduser()
        if _looks_like_project_root(candidate):
            return candidate

    module_dir = Path(__file__).resolve().parent
    for candidate in (module_dir, *module_dir.parents):
        if _looks_like_project_root(candidate):
            return candidate
        nested_candidate = candidate / project_name
        if _looks_like_project_root(nested_candidate):
            return nested_candidate
    return None


def resolve_google_drive_root() -> Path:
    env_root = os.getenv("GOOGLE_DRIVE_ROOT")
    candidates = []
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.extend(
        [
            Path("G:/My Drive"),
            Path("/content/drive/MyDrive"),
            Path.home() / "My Drive",
            Path.home() / "Google Drive" / "My Drive",
            Path.home() / "Google Drive",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate your Google Drive root. Set GOOGLE_DRIVE_ROOT or update "
        "the path candidates in utils.resolve_google_drive_root()."
    )


def get_project_paths(
    google_drive_root: Optional[Path | str] = None,
    project_name: str = DEFAULT_PROJECT_NAME,
    dataset_filename: str = DEFAULT_DATASET_FILENAME,
    datasets_dir_name: str = DEFAULT_DATASETS_DIR_NAME,
) -> ProjectPaths:
    local_project_root = resolve_local_project_root(project_name=project_name)
    if local_project_root is not None:
        project_root = local_project_root
        drive_root = project_root.parent
        env_dataset_path = os.getenv("XAI_DATASET_PATH")
        dataset_candidates = []
        if env_dataset_path:
            dataset_candidates.append(Path(env_dataset_path).expanduser())
        dataset_candidates.extend(
            [
                project_root / "data" / dataset_filename,
                project_root / dataset_filename,
                drive_root / datasets_dir_name / dataset_filename,
            ]
        )
        dataset_path = next((candidate for candidate in dataset_candidates if candidate.exists()), dataset_candidates[0])
        return ProjectPaths(
            google_drive_root=drive_root,
            project_root=project_root,
            dataset_path=dataset_path,
            model_dir=project_root / "models",
            cache_dir=project_root / "cache",
            results_dir=project_root / "results",
        )

    drive_root = Path(google_drive_root) if google_drive_root is not None else resolve_google_drive_root()
    project_root = drive_root / project_name
    dataset_path = drive_root / datasets_dir_name / dataset_filename
    return ProjectPaths(
        google_drive_root=drive_root,
        project_root=project_root,
        dataset_path=dataset_path,
        model_dir=project_root / "models",
        cache_dir=project_root / "cache",
        results_dir=project_root / "results",
    )


def safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def compute_feature_ranges(matrix: np.ndarray, feature_names: Sequence[str]) -> dict[str, dict[str, float]]:
    matrix = np.asarray(matrix, dtype=float)
    ranges: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(feature_names):
        column = matrix[:, idx]
        ranges[str(name)] = {
            "min": float(np.min(column)),
            "max": float(np.max(column)),
            "mean": float(np.mean(column)),
            "std": float(np.std(column)),
        }
    return ranges


def encode_labels(labels: Iterable[Any], label_encoder: Any | None) -> np.ndarray:
    labels_array = np.asarray(list(labels))
    if label_encoder is None:
        return labels_array.astype(int)
    return label_encoder.transform(labels_array)


def decode_prediction(prediction: Any, label_encoder: Any | None) -> str:
    if prediction is None or (isinstance(prediction, float) and np.isnan(prediction)):
        return "Rejected"
    if label_encoder is None:
        return str(prediction)
    try:
        return str(label_encoder.inverse_transform([int(prediction)])[0])
    except Exception:
        return str(prediction)


def build_probability_dataframe(probabilities: Sequence[float], label_encoder: Any | None) -> pd.DataFrame:
    probs = np.asarray(probabilities, dtype=float)
    return pd.DataFrame(
        {
            "class": [decode_prediction(idx, label_encoder) for idx in range(len(probs))],
            "probability": probs,
        }
    )


def choose_auto_indices(index: pd.Index, count: int, seed: int) -> list[int]:
    index_values = np.asarray(index, dtype=int)
    if count <= 0:
        return []
    count = min(int(count), len(index_values))
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(index_values, size=count, replace=False)
    return [int(value) for value in np.sort(chosen)]


def parse_index_spec(spec: str, valid_index: pd.Index) -> list[int]:
    if not spec.strip():
        return []
    valid_values = {int(value) for value in valid_index.tolist()}
    ordered: list[int] = []
    seen: set[int] = set()
    for token in [part.strip() for part in spec.split(",") if part.strip()]:
        values: list[int]
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            start = int(start_str.strip())
            end = int(end_str.strip())
            step = 1 if end >= start else -1
            values = list(range(start, end + step, step))
        else:
            values = [int(token)]
        for value in values:
            if value not in valid_values:
                raise ValueError(f"Row index {value} is outside the dataset index range.")
            if value not in seen:
                ordered.append(value)
                seen.add(value)
    return ordered
