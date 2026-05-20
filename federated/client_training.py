from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

from .model_init import build_mlp_model, get_params, init_model_shapes, set_params


def train_client_mlp(client_split: Dict, global_params, round_index: int, config: Dict):
    """Train local MLP model for one client and return updated params + sample weight."""
    seed = int(config.get("random_state", 42)) + int(round_index)
    hidden = tuple(config.get("hidden_layers", (128, 64, 32, 16)))
    local_epochs = int(config.get("local_epochs", 20))
    local_alpha = float(config.get("mlp_alpha", 0.0001))
    local_lr = float(config.get("learning_rate", 0.001))

    model = build_mlp_model(
        hidden_layer_sizes=hidden,
        random_state=seed,
        max_iter=1,
        warm_start=True,
        alpha=local_alpha,
        learning_rate_init=local_lr,
    )
    init_model_shapes(model, client_split["X_train"], client_split["y_train"])
    set_params(model, global_params)

    for _ in range(max(1, local_epochs)):
        model.partial_fit(client_split["X_train"], client_split["y_train"].ravel())

    return get_params(model), int(len(client_split["y_train"]))


def evaluate_client(model, client_split: Dict) -> Dict[str, float]:
    y_true = np.asarray(client_split["y_test"], dtype=float).reshape(-1)
    pred = np.asarray(model.predict(client_split["X_test"]), dtype=float).reshape(-1)
    return {
        "r2": float(r2_score(y_true, pred)),
        "mae": float(mean_absolute_error(y_true, pred)),
        "n": int(len(y_true)),
        "y_true": y_true,
        "y_pred": pred,
    }
