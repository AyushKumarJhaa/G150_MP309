"""Model training, MLflow experiment tracking, and model registry."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from src.mp309.cleaning import clean_training_data, prepare_inference_features
from src.mp309.config import PROJECT_ROOT, file_sha256, load_params, resolve_path


def build_estimator(model_spec: dict[str, Any], random_state: int) -> Any:
    """Instantiate a scikit-learn regressor from a config dict."""
    name = model_spec["name"]
    if name in ("ridge", "poly_ridge"):
        return Ridge(alpha=float(model_spec.get("alpha", 1.0)))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(model_spec.get("n_estimators", 200)),
            max_depth=model_spec.get("max_depth", 10),
            random_state=random_state,
            n_jobs=-1,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=int(model_spec.get("max_iter", 200)),
            learning_rate=float(model_spec.get("learning_rate", 0.05)),
            max_depth=model_spec.get("max_depth", 5),
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model type: {name}")


def build_pipeline(
    model_spec: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int,
) -> Pipeline:
    """Build a preprocessing + regression scikit-learn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )
    regressor = build_estimator(model_spec, random_state=random_state)
    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
    if model_spec["name"] == "poly_ridge":
        steps.append(
            (
                "poly",
                PolynomialFeatures(
                    degree=int(model_spec.get("degree", 2)),
                    include_bias=False,
                ),
            )
        )
    steps.append(("regressor", regressor))
    return Pipeline(steps=steps)


def train_v1(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Clean train.csv, run 3+ MLflow experiments, register v1, and set @champion."""
    cfg = params or load_params()
    os.chdir(PROJECT_ROOT)

    data_cfg = cfg["data"]
    proj_cfg = cfg["project"]
    feat_cfg = cfg["features"]
    mlflow_cfg = cfg["mlflow"]
    train_cfg = cfg["training"]

    raw_train_path = resolve_path(data_cfg["raw_train_path"])
    data_sha256 = file_sha256(raw_train_path)

    raw_df = pd.read_csv(raw_train_path)
    clean_df = clean_training_data(raw_df, cfg)
    cleaned_path = resolve_path(data_cfg["cleaned_train_path"])
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(cleaned_path, index=False)

    numeric_cols = list(feat_cfg["numeric"])
    categorical_cols = list(feat_cfg["categorical"])
    target_col = proj_cfg["target_column"]
    random_state = int(train_cfg["random_state"])

    X = prepare_inference_features(clean_df, cfg)
    y = clean_df[target_col].to_numpy()

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    results: list[dict[str, Any]] = []

    for model_spec in train_cfg["models"]:
        model_name = model_spec["name"]
        pipeline = build_pipeline(model_spec, numeric_cols, categorical_cols, random_state)
        cv_preds = cross_val_predict(pipeline, X, y, cv=cv)
        cv_mae = float(mean_absolute_error(y, cv_preds))

        pipeline.fit(X, y)
        train_mae = float(mean_absolute_error(y, pipeline.predict(X)))

        with mlflow.start_run(run_name=f"v1_{model_name}") as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("stage", "v1")
            for k, v in model_spec.items():
                if k != "name":
                    mlflow.log_param(k, v)
            mlflow.log_metric("cv_mae", cv_mae)
            mlflow.log_metric("train_mae", train_mae)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
            )
            results.append(
                {
                    "run_id": run.info.run_id,
                    "model_spec": model_spec,
                    "cv_mae": cv_mae,
                    "pipeline": pipeline,
                }
            )

    best = min(results, key=lambda r: r["cv_mae"])
    reg_name = mlflow_cfg["registered_model_name"]
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", reg_name)
    client = MlflowClient()
    client.set_registered_model_alias(reg_name, "champion", mv.version)

    model_out = resolve_path(cfg["serving"]["model_path"])
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], model_out)

    return {
        "experiment_name": mlflow_cfg["experiment_name"],
        "best_run_id": best["run_id"],
        "best_model_spec": best["model_spec"],
        "registered_model_name": reg_name,
        "champion_version": int(mv.version),
        "cv_mae": round(best["cv_mae"], 4),
        "data_sha256": data_sha256,
        "all_runs": [
            {"model": r["model_spec"]["name"], "run_id": r["run_id"], "cv_mae": r["cv_mae"]}
            for r in results
        ],
    }


if __name__ == "__main__":
    import json

    summary = train_v1()
    print(json.dumps(summary, indent=2))
