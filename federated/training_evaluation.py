from typing import Dict, List, Tuple

import numpy as np

from .client_training import evaluate_client, train_client_mlp
from .model_init import (
    aggregate_ckks,
    build_mlp_model,
    get_params,
    init_model_shapes,
    set_params,
    weighted_average_plain,
)


def run_federated_training_eval(split_clients: List[Dict], config: Dict) -> Tuple[object, List[float], List[float], bool, np.ndarray, np.ndarray]:
    """Run round-based federated MLP training and weighted evaluation."""
    rounds = int(config.get("rounds", 30))
    hidden = tuple(config.get("hidden_layers", (192, 128, 64, 32)))
    use_he = bool(config.get("use_he", False))
    strict_he = bool(config.get("strict_he", False))

    history_r2: List[float] = []
    history_mae: List[float] = []
    he_enabled = False
    final_y_true = np.array([], dtype=float)
    final_y_pred = np.array([], dtype=float)

    global_model = build_mlp_model(
        hidden_layer_sizes=hidden,
        random_state=int(config.get("random_state", 42)),
        alpha=float(config.get("mlp_alpha", 0.0001)),
        learning_rate_init=float(config.get("learning_rate", 0.001)),
    )
    init_model_shapes(global_model, split_clients[0]["X_train"], split_clients[0]["y_train"])
    global_params = get_params(global_model)

    for round_idx in range(rounds):
        local_params = []
        local_weights = []
        for client in split_clients:
            params, n = train_client_mlp(client, global_params, round_idx, config)
            local_params.append(params)
            local_weights.append(n)

        aggregated = None
        if use_he:
            aggregated = aggregate_ckks(
                local_params,
                template_params=global_params,
                weights=local_weights,
                poly_modulus_degree=int(config.get("poly_modulus_degree", 8192)),
                global_scale_exp=int(config.get("global_scale_exp", 40)),
            )
            if aggregated is not None:
                he_enabled = True
            elif strict_he:
                raise RuntimeError("HE requested but TenSEAL CKKS aggregation is unavailable")

        if aggregated is None:
            aggregated = weighted_average_plain(local_params, local_weights)

        global_params = aggregated
        set_params(global_model, global_params)

        eval_rows = [evaluate_client(global_model, client) for client in split_clients]
        n_total = np.sum([row["n"] for row in eval_rows])
        round_r2 = float(np.sum([row["r2"] * row["n"] for row in eval_rows]) / n_total)
        round_mae = float(np.sum([row["mae"] * row["n"] for row in eval_rows]) / n_total)
        history_r2.append(round_r2)
        history_mae.append(round_mae)

        # Keep final-round pooled predictions for actual-vs-predicted evaluation plots.
        if round_idx == rounds - 1:
            y_true_parts = [np.asarray(row.get("y_true", []), dtype=float).reshape(-1) for row in eval_rows]
            y_pred_parts = [np.asarray(row.get("y_pred", []), dtype=float).reshape(-1) for row in eval_rows]
            if y_true_parts and y_pred_parts:
                final_y_true = np.concatenate(y_true_parts)
                final_y_pred = np.concatenate(y_pred_parts)

    return global_model, history_r2, history_mae, he_enabled, final_y_true, final_y_pred
