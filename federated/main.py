from typing import Any, Dict, List, Optional

import numpy as np

from .data_processing import prepare_client_splits
from .training_evaluation import run_federated_training_eval


def run_federated_pipeline(client_data: List[Dict], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Main federated orchestrator: data split -> model init/train -> eval -> summary."""
    if not client_data:
        raise ValueError("client_data is empty")

    config = config or {}
    use_flower = bool(config.get("use_flower", False))
    strict_flower = bool(config.get("strict_flower", False))

    flower_available = False
    flower_import_error = None
    if use_flower:
        try:
            import flwr as fl  # noqa: F401
            flower_available = True
        except Exception as exc:
            flower_import_error = str(exc)
            if strict_flower:
                raise RuntimeError("Flower is not installed in this Python environment") from exc

    split_clients = prepare_client_splits(
        client_data,
        min_samples=int(config.get("min_samples", 6)),
        test_size=float(config.get("test_size", 0.25)),
        random_state=int(config.get("random_state", 42)),
    )
    if not split_clients:
        raise ValueError("No clients with enough samples for train/test split")

    global_model, history_r2, history_mae, he_enabled, final_y_true, final_y_pred = run_federated_training_eval(split_clients, config)

    return {
        "status": "ok",
        "global_model": {
            "model": global_model,
            "model_name": "FlowerHEFedAvgMLPRegressor" if flower_available else "HEFedAvgMLPRegressor",
            "feature_names": None,
            "training_target": np.concatenate([np.asarray(c["y_train"]).reshape(-1) for c in split_clients]),
        },
        "summary": {
            "clients_used": int(len(split_clients)),
            "rounds": int(config.get("rounds", 20)),
            "history_r2": history_r2,
            "history_mae": history_mae,
            "mean_client_r2": float(history_r2[-1]) if history_r2 else float("nan"),
            "eval_y_true": final_y_true.tolist(),
            "eval_y_pred": final_y_pred.tolist(),
            "framework": "flower" if flower_available else ("fedavg-fallback" if use_flower else "fedavg"),
            "framework_requested": "flower" if use_flower else "fedavg",
            "requested_model_type": str(config.get("model_type", "MLP")).upper(),
            "effective_model_type": "MLPRegressor",
            "flower_available": flower_available,
            "flower_import_error": flower_import_error,
            "he_requested": bool(config.get("use_he", False)),
            "he_enabled": he_enabled,
            "he_scheme": str(config.get("he_scheme", "CKKS")),
            "he_note": "CKKS aggregation used when TenSEAL is available; otherwise plaintext FedAvg fallback.",
        },
    }
