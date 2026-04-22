from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
from art.estimators.classification import PyTorchClassifier

DEFAULT_ATTACK_PARAMS: dict[str, dict[str, Any]] = {
    "FGSM": {
        "norm": np.inf,
        "eps": 0.2,
        "targeted": False,
        "batch_size": 64,
    },
    "PGD": {
        "norm": np.inf,
        "eps": 0.2,
        "eps_step": 0.02,
        "max_iter": 20,
        "targeted": False,
        "num_random_init": 0,
        "batch_size": 64,
    },
}


class ProxyNN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dims: tuple[int, ...] = (128, 64), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def infer_proxy_num_classes(proxy_model: nn.Module) -> int:
    linear_layers = [module for module in proxy_model.modules() if isinstance(module, nn.Linear)]
    if not linear_layers:
        raise ValueError("Could not infer proxy model output dimension.")
    return int(linear_layers[-1].out_features)


def build_art_classifier(proxy_model: nn.Module, input_dim: int, device: Optional[str] = None) -> PyTorchClassifier:
    runtime_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    proxy_model = proxy_model.to(runtime_device)
    proxy_model.eval()
    return PyTorchClassifier(
        model=proxy_model,
        loss=nn.CrossEntropyLoss(),
        input_shape=(int(input_dim),),
        nb_classes=infer_proxy_num_classes(proxy_model),
        optimizer=None,
        clip_values=None,
    )


def generate_attack_samples(
    attack_name: str,
    proxy_model: nn.Module,
    X_source: np.ndarray,
    attack_params: Optional[dict[str, Any]] = None,
    device: Optional[str] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    normalized_name = (attack_name or "None").strip().upper()
    model_inputs = np.asarray(X_source, dtype=np.float32)
    if normalized_name == "NONE":
        return model_inputs.copy(), {"attack_name": "None", "params": {}, "elapsed_seconds": 0.0}

    if normalized_name not in DEFAULT_ATTACK_PARAMS:
        raise ValueError(f"Unsupported attack type: {attack_name}")

    params = dict(DEFAULT_ATTACK_PARAMS[normalized_name])
    if attack_params:
        params.update(attack_params)

    classifier = build_art_classifier(proxy_model, input_dim=model_inputs.shape[1], device=device)
    start_time = time.time()
    if normalized_name == "FGSM":
        attack = FastGradientMethod(
            estimator=classifier,
            norm=params["norm"],
            eps=params["eps"],
            targeted=params["targeted"],
            batch_size=params["batch_size"],
        )
    else:
        attack = ProjectedGradientDescent(
            estimator=classifier,
            norm=params["norm"],
            eps=params["eps"],
            eps_step=params["eps_step"],
            max_iter=params["max_iter"],
            targeted=params["targeted"],
            num_random_init=params["num_random_init"],
            batch_size=params["batch_size"],
        )
    attacked = attack.generate(x=model_inputs)
    elapsed = time.time() - start_time
    metadata = {
        "attack_name": normalized_name,
        "params": {key: (str(value) if key == "norm" else value) for key, value in params.items()},
        "elapsed_seconds": float(elapsed),
        "num_samples": int(model_inputs.shape[0]),
        "num_features": int(model_inputs.shape[1]),
    }
    return np.asarray(attacked, dtype=np.float32), metadata
