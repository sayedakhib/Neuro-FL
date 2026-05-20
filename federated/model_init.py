from typing import List, Optional

import numpy as np
from sklearn.neural_network import MLPRegressor


def build_mlp_model(
    hidden_layer_sizes: Optional[tuple] = None,
    random_state: int = 42,
    max_iter: int = 1,
    warm_start: bool = True,
    alpha: float = 0.0001,
    learning_rate_init: float = 0.001,
) -> MLPRegressor:
    hidden = hidden_layer_sizes or (128, 64, 32, 16)
    return MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=float(alpha),
        learning_rate="adaptive",
        learning_rate_init=float(learning_rate_init),
        random_state=int(random_state),
        max_iter=int(max_iter),
        warm_start=bool(warm_start),
    )


def init_model_shapes(model: MLPRegressor, X_seed: np.ndarray, y_seed: np.ndarray) -> None:
    seed_n = min(5, len(y_seed))
    model.partial_fit(X_seed[:seed_n], y_seed[:seed_n].ravel())


def get_params(model: MLPRegressor) -> List[np.ndarray]:
    return [w.copy() for w in model.coefs_] + [b.copy() for b in model.intercepts_]


def set_params(model: MLPRegressor, parameters: List[np.ndarray]) -> MLPRegressor:
    num_layers = len(parameters) // 2
    model.coefs_ = [np.asarray(w).copy() for w in parameters[:num_layers]]
    model.intercepts_ = [np.asarray(b).copy() for b in parameters[num_layers:]]
    return model


def flatten_weights(weights: List[np.ndarray]) -> np.ndarray:
    return np.concatenate([w.reshape(-1) for w in weights])


def reshape_weights(flat_weights: np.ndarray, template_params: List[np.ndarray]) -> List[np.ndarray]:
    reshaped: List[np.ndarray] = []
    offset = 0
    for param in template_params:
        size = int(np.prod(param.shape))
        arr = np.asarray(flat_weights[offset : offset + size], dtype=float).reshape(param.shape)
        reshaped.append(arr)
        offset += size
    return reshaped


def weighted_average_plain(params_list: List[List[np.ndarray]], weights: List[int]) -> List[np.ndarray]:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    out = [np.zeros_like(p, dtype=float) for p in params_list[0]]
    for local_params, alpha in zip(params_list, w):
        for i, p in enumerate(local_params):
            out[i] += alpha * p
    return out


def aggregate_ckks(
    params_list: List[List[np.ndarray]],
    template_params: List[np.ndarray],
    weights: Optional[List[int]] = None,
    poly_modulus_degree: int = 8192,
    global_scale_exp: int = 40,
):
    try:
        import tenseal as ts
    except Exception:
        return None

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_modulus_degree,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.global_scale = 2**int(global_scale_exp)
    context.generate_galois_keys()

    if weights is None or len(weights) != len(params_list):
        weight_arr = np.ones(len(params_list), dtype=float)
    else:
        weight_arr = np.asarray(weights, dtype=float)
        if np.sum(weight_arr) <= 0:
            weight_arr = np.ones(len(params_list), dtype=float)
    weight_arr = weight_arr / np.sum(weight_arr)

    encrypted_sum = None
    for params, alpha in zip(params_list, weight_arr):
        flat = flatten_weights(params).astype(float)
        vec = ts.ckks_vector(context, (alpha * flat).tolist())
        encrypted_sum = vec if encrypted_sum is None else encrypted_sum + vec

    decrypted_flat = np.asarray(encrypted_sum.decrypt(), dtype=float)
    return reshape_weights(decrypted_flat, template_params)
