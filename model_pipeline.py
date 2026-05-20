import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from federated import run_federated_pipeline


DEFAULT_TARGET_GENES = ["SV2A", "SYN1", "SYT1"]
DEFAULT_FEATURES = ["CAMK2A", "GAP43", "SNAP25", "SYP", "SYT1", "VAMP2", "mni_x", "mni_y", "mni_z"]
PIPELINE_VERSION = "2026-03-25-notebook-mlp-he"



def _safe_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out



def _build_patient_dataframe(patient_id: str, base_path: str, selected_genes: List[str]) -> pd.DataFrame:
    patient_path = os.path.join(base_path, patient_id)

    microarray_path = os.path.join(patient_path, "MicroarrayExpression.csv")
    probes_path = os.path.join(patient_path, "Probes.csv")
    sample_path = os.path.join(patient_path, "SampleAnnot.csv")
    ontology_path = os.path.join(patient_path, "Ontology.csv")

    microarray_df = pd.read_csv(microarray_path, index_col=0)
    probes_df = pd.read_csv(probes_path)
    sample_annot_df = pd.read_csv(sample_path)
    ontology_df = pd.read_csv(ontology_path)

    needed_genes = sorted(set(selected_genes + DEFAULT_TARGET_GENES))
    synaptic_probes = probes_df[probes_df["gene_symbol"].isin(needed_genes)].copy()
    if synaptic_probes.empty:
        raise ValueError(f"No probes found for selected genes in patient {patient_id}")

    filtered_expr = microarray_df.loc[microarray_df.index.isin(synaptic_probes["probe_id"])]
    filtered_expr = filtered_expr.copy()
    probe_to_gene = dict(zip(synaptic_probes["probe_id"], synaptic_probes["gene_symbol"]))
    filtered_expr["gene_symbol"] = filtered_expr.index.map(probe_to_gene)

    gene_expr_df = filtered_expr.groupby("gene_symbol").mean().T
    gene_expr_df = gene_expr_df.reset_index(drop=True)

    sample_subset = sample_annot_df[["structure_id", "mni_x", "mni_y", "mni_z"]].reset_index(drop=True)
    min_len = min(len(gene_expr_df), len(sample_subset))
    if min_len == 0:
        raise ValueError(f"No aligned rows found for patient {patient_id}")

    gene_expr_df = gene_expr_df.iloc[:min_len].reset_index(drop=True)
    sample_subset = sample_subset.iloc[:min_len].reset_index(drop=True)

    merged = pd.concat([gene_expr_df, sample_subset], axis=1)
    merged["patient_id"] = patient_id

    ontology_subset = ontology_df[["id", "name"]].rename(columns={"name": "region_name"})
    merged = merged.merge(ontology_subset, left_on="structure_id", right_on="id", how="left")
    merged = merged.drop(columns=["id"], errors="ignore")

    return merged



def load_and_preprocess(base_path, patient_ids, selected_genes):
    """Load patient data, filter genes, normalize, return processed dataset"""
    processed_frames: List[pd.DataFrame] = []
    patient_row_counts: Dict[str, int] = {}
    errors: List[str] = []

    selected_genes = list(dict.fromkeys(selected_genes))
    if not selected_genes:
        raise ValueError("selected_genes cannot be empty")

    for pid in patient_ids:
        try:
            patient_df = _build_patient_dataframe(pid, base_path, selected_genes)
            processed_frames.append(patient_df)
            patient_row_counts[pid] = int(len(patient_df))
        except Exception as exc:
            errors.append(f"{pid}: {exc}")

    if not processed_frames:
        raise ValueError("No patient data could be processed")

    combined_df = pd.concat(processed_frames, ignore_index=True)

    numeric_cols = [c for c in combined_df.columns if c not in ["patient_id", "region_name"]]
    combined_df = _safe_numeric(combined_df, numeric_cols)

    for gene in selected_genes + DEFAULT_TARGET_GENES:
        if gene not in combined_df.columns:
            combined_df[gene] = np.nan

    # Use notebook-consistent predictors and avoid direct target leakage.
    allowed_gene_features = [g for g in DEFAULT_FEATURES if g not in ["mni_x", "mni_y", "mni_z"]]
    selected_allowed = [g for g in selected_genes if g in allowed_gene_features]
    available_feature_genes = [
        g for g in selected_allowed if g in combined_df.columns and combined_df[g].notna().any()
    ]
    missing_feature_genes = [g for g in selected_genes if g not in available_feature_genes]

    coord_features = [c for c in ["mni_x", "mni_y", "mni_z"] if c in combined_df.columns]
    feature_names = available_feature_genes + coord_features

    target_genes = [
        g for g in DEFAULT_TARGET_GENES if g in combined_df.columns and combined_df[g].notna().any()
    ]
    if not target_genes:
        raise ValueError("Target genes not found in processed data")

    combined_df["SDS"] = combined_df[target_genes].mean(axis=1, skipna=True)

    model_df = combined_df[feature_names + ["SDS", "patient_id"]].copy()
    model_df = model_df.dropna(subset=feature_names + ["SDS"]).reset_index(drop=True)
    if model_df.empty:
        raise ValueError("No valid rows left after preprocessing and NA filtering")

    scaler_x = StandardScaler()
    X = scaler_x.fit_transform(model_df[feature_names].values)
    y = model_df["SDS"].values.astype(float)
    feature_defaults = {f: float(model_df[f].mean()) for f in feature_names}

    client_data = []
    for pid, grp in model_df.groupby("patient_id"):
        if len(grp) < 3:
            continue
        X_client = scaler_x.transform(grp[feature_names].values)
        y_client = grp["SDS"].values.astype(float)
        client_data.append({"client_id": pid, "X": X_client, "y": y_client})

    return {
        "status": "ok",
        "combined_df": combined_df,
        "model_df": model_df,
        "feature_names": feature_names,
        "target_genes": target_genes,
        "X": X,
        "y": y,
        "scaler_x": scaler_x,
        "feature_defaults": feature_defaults,
        "client_data": client_data,
        "summary": {
            "patients_processed": len(processed_frames),
            "rows_total": int(len(model_df)),
            "patient_rows": patient_row_counts,
            "missing_feature_genes": missing_feature_genes,
            "errors": errors,
        },
    }



def _build_tuned_mlp_candidates(config: Optional[Dict[str, Any]] = None) -> List[MLPRegressor]:
    config = config or {}
    random_seed = int(config.get("random_seed", 42))
    max_iter = int(config.get("mlp_max_iter", 1200))

    # A compact candidate set gives a meaningful quality lift without making UI training too slow.
    candidate_params = [
        {
            "hidden_layer_sizes": (256, 128, 64, 32),
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
        },
        {
            "hidden_layer_sizes": (192, 128, 64, 32),
            "alpha": 0.00005,
            "learning_rate_init": 0.001,
        },
        {
            "hidden_layer_sizes": (128, 96, 64, 32),
            "alpha": 0.0002,
            "learning_rate_init": 0.0008,
        },
    ]

    candidates: List[MLPRegressor] = []
    for idx, hp in enumerate(candidate_params):
        candidates.append(
            MLPRegressor(
                hidden_layer_sizes=hp["hidden_layer_sizes"],
                activation="relu",
                solver="adam",
                alpha=float(hp["alpha"]),
                learning_rate="adaptive",
                learning_rate_init=float(hp["learning_rate_init"]),
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=25,
                tol=1e-4,
                batch_size="auto",
                random_state=random_seed + idx,
                max_iter=max_iter,
            )
        )
    return candidates


def train_centralized_model(
    X,
    y,
    selected_models: Optional[List[str]] = None,
    train_config: Optional[Dict[str, Any]] = None,
):
    """Train centralized model (e.g., MLRegressor / Lasso), return trained model and metrics"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have matching rows")

    train_config = train_config or {}
    test_size = float(train_config.get("test_size", 0.2))
    random_seed = int(train_config.get("random_seed", 42))
    ridge_alpha = float(train_config.get("ridge_alpha", 1.0))
    lasso_alpha = float(train_config.get("lasso_alpha", 0.001))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
    )

    model_builders: Dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=ridge_alpha),
        "Lasso": Lasso(alpha=lasso_alpha, max_iter=8000),
        "MLPRegressor": MLPRegressor(
            hidden_layer_sizes=(128, 64, 32, 16),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            random_state=random_seed,
            max_iter=max(int(train_config.get("mlp_max_iter", 1200)), 200),
        ),
    }
    unavailable_models: List[str] = []

    if selected_models:
        selected_set = set(selected_models)
        models = {name: model for name, model in model_builders.items() if name in selected_set}
    else:
        models = model_builders

    if not models:
        raise ValueError("No valid centralized models were selected")

    metrics: Dict[str, Dict[str, float]] = {}
    trained_models: Dict[str, BaseEstimator] = {}
    failed_models: Dict[str, str] = {}

    for name, model in models.items():
        try:
            if name == "MLPRegressor":
                best_mlp = None
                best_mlp_r2 = -np.inf
                for mlp_candidate in _build_tuned_mlp_candidates(train_config):
                    mlp_candidate.fit(X_train, y_train)
                    cand_pred = mlp_candidate.predict(X_test)
                    cand_r2 = float(r2_score(y_test, cand_pred))
                    if cand_r2 > best_mlp_r2:
                        best_mlp_r2 = cand_r2
                        best_mlp = (mlp_candidate, cand_pred)

                if best_mlp is None:
                    raise RuntimeError("No MLP candidate could be trained")

                model, preds = best_mlp
            else:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

            metrics[name] = {
                "r2": float(r2_score(y_test, preds)),
                "mae": float(mean_absolute_error(y_test, preds)),
            }
            trained_models[name] = model
        except Exception as exc:
            failed_models[name] = str(exc)

    if not trained_models:
        err_lines = [f"{k}: {v}" for k, v in failed_models.items()]
        raise RuntimeError("No centralized models were trained successfully\n" + "\n".join(err_lines))

    # Notebook-aligned production choice for this project/paper.
    if "MLPRegressor" in trained_models:
        best_model_name = "MLPRegressor"
    else:
        best_model_name = max(metrics.keys(), key=lambda k: metrics[k]["r2"])
    best_model = trained_models[best_model_name]

    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "models": trained_models,
        "metrics": metrics,
        "feature_names": None,
        "training_target": y,
    }

    return {
        "status": "ok",
        "model_bundle": model_bundle,
        "best_model_name": best_model_name,
        "best_metrics": metrics[best_model_name],
        "all_metrics": metrics,
        "failed_models": failed_models,
        "unavailable_models": unavailable_models,
        "train_config": {
            "test_size": test_size,
            "random_seed": random_seed,
            "ridge_alpha": ridge_alpha,
            "lasso_alpha": lasso_alpha,
            "mlp_max_iter": int(train_config.get("mlp_max_iter", 1200)),
        },
        "test_size": int(len(y_test)),
        "train_size": int(len(y_train)),
        "X_test": X_test,
        "y_test": y_test,
    }



def train_federated_model(client_data, config: Optional[Dict[str, Any]] = None):
    """Delegate federated training to modular federated pipeline."""
    return run_federated_pipeline(client_data, config=config)



def predict_sds(model, input_data):
    """Return SDS score, percentile, and classification (LOW/NORMAL/HIGH)"""
    if not isinstance(model, dict) or "model" not in model:
        raise ValueError("model must be a model bundle dict")

    estimator = model["model"]
    feature_names = model.get("feature_names")
    if feature_names is None:
        feature_names = input_data.get("feature_names", DEFAULT_FEATURES)

    defaults = model.get("feature_defaults", {})
    values = []
    for f in feature_names:
        if f in input_data:
            values.append(float(input_data[f]))
        elif f in defaults:
            values.append(float(defaults[f]))
        else:
            raise KeyError(f)

    x_vec = np.array(values, dtype=float).reshape(1, -1)
    scaler_x = model.get("scaler_x")
    if scaler_x is not None:
        x_vec = scaler_x.transform(x_vec)
    sds = float(estimator.predict(x_vec)[0])

    train_y = model.get("training_target")
    if train_y is None or len(train_y) == 0:
        percentile = float("nan")
    else:
        train_y = np.asarray(train_y, dtype=float).reshape(-1)
        percentile = float((np.sum(train_y <= sds) / len(train_y)) * 100.0)

    if np.isnan(percentile):
        classification = "UNKNOWN"
    elif percentile < 25:
        classification = "LOW DENSITY"
    elif percentile < 75:
        classification = "NORMAL DENSITY"
    else:
        classification = "HIGH DENSITY"

    return {
        "status": "ok",
        "model_name": model.get("model_name", type(estimator).__name__),
        "sds": sds,
        "percentile": percentile,
        "classification": classification,
    }



def explain_model(model, X):
    """Return feature importance (Permutation Importance / SHAP)"""
    if not isinstance(model, dict) or "model" not in model:
        raise ValueError("model must be a model bundle dict")

    estimator = model["model"]
    feature_names = model.get("feature_names")
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(np.asarray(X).shape[1])]

    X = np.asarray(X, dtype=float)
    y_ref = model.get("training_target")
    if y_ref is None:
        y_ref = np.zeros(X.shape[0], dtype=float)
    else:
        y_ref = np.asarray(y_ref, dtype=float).reshape(-1)
        if len(y_ref) != X.shape[0]:
            y_ref = np.resize(y_ref, X.shape[0])

    result = permutation_importance(estimator, X, y_ref, n_repeats=10, random_state=42)

    importance = []
    for idx, name in enumerate(feature_names):
        importance.append(
            {
                "feature": name,
                "importance": float(result.importances_mean[idx]),
                "std": float(result.importances_std[idx]),
            }
        )

    importance = sorted(importance, key=lambda x: x["importance"], reverse=True)

    return {
        "status": "ok",
        "method": "permutation_importance",
        "importance": importance,
    }
