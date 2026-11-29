"""Drift monitoring (PSI), group MAE analysis, v2 retraining, and holdout prediction."""

from __future__ import annotations

import os
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.mp309.cleaning import clean_training_data, prepare_inference_features
from src.mp309.config import PROJECT_ROOT, file_sha256, load_params, resolve_path
from src.mp309.diagnostics import run_all_diagnostics
from src.mp309.train import build_pipeline


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using equal-width bins on expected range."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    min_val, max_val = float(np.min(exp)), float(np.max(exp))
    if min_val == max_val:
        return 0.0
    edges = np.linspace(min_val, max_val, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_and_retrain(
    params: dict[str, Any] | None = None,
    v1_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run PSI drift check, subgroup MAE, chronological 70/30 retrain, and holdout scoring."""
    cfg = params or load_params()
    os.chdir(PROJECT_ROOT)

    data_cfg = cfg["data"]
    proj_cfg = cfg["project"]
    feat_cfg = cfg["features"]
    mlflow_cfg = cfg["mlflow"]
    mon_cfg = cfg["monitoring"]

    raw_train_path = resolve_path(data_cfg["raw_train_path"])
    data_sha256 = file_sha256(raw_train_path)
    raw_train = pd.read_csv(raw_train_path)
    clean_train = clean_training_data(raw_train, cfg)
    later_df = pd.read_csv(resolve_path(data_cfg["raw_later_path"]))
    holdout_df = pd.read_csv(resolve_path(data_cfg["holdout_path"]))

    numeric_cols = list(feat_cfg["numeric"])
    categorical_cols = list(feat_cfg["categorical"])
    target_col = proj_cfg["target_column"]
    group_col = proj_cfg["group_column"]
    date_col = proj_cfg["date_column"]
    id_col = proj_cfg["id_column"]
    bins = int(mon_cfg["psi_bins"])

    # 1. PSI for every numeric column (cleaned train vs later)
    psi_scores = {
        col: round(compute_psi(clean_train[col].to_numpy(), later_df[col].to_numpy(), bins=bins), 4)
        for col in numeric_cols
    }
    most_drifted = max(psi_scores, key=lambda c: psi_scores[c])

    # Load v1 model from MLflow registry (version 1) or model.joblib
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])
    reg_name = mlflow_cfg["registered_model_name"]
    v1_model = mlflow.sklearn.load_model(f"models:/{reg_name}/1")

    # 2. v1 MAE on later.csv per value of team
    X_later = prepare_inference_features(later_df, cfg)
    y_later = later_df[target_col].to_numpy()
    later_preds_v1 = v1_model.predict(X_later)

    mae_by_group: dict[str, float] = {}
    for team_val in sorted(later_df[group_col].unique()):
        mask = (later_df[group_col] == team_val).to_numpy()
        mae_by_group[str(team_val)] = round(
            float(mean_absolute_error(y_later[mask], later_preds_v1[mask])), 4
        )
    worst_group = max(mae_by_group, key=lambda g: mae_by_group[g])

    # 3. Sort later.csv by date, retrain v2 on cleaned train + first 70% of later.csv
    later_sorted = later_df.sort_values([date_col, id_col]).reset_index(drop=True)
    split_idx = int(len(later_sorted) * float(mon_cfg["retrain_split_fraction"]))
    later_train = later_sorted.iloc[:split_idx].copy()
    later_check = later_sorted.iloc[split_idx:].copy()

    combined_train = pd.concat(
        [
            prepare_inference_features(clean_train, cfg).assign(**{target_col: clean_train[target_col].values}),
            prepare_inference_features(later_train, cfg).assign(**{target_col: later_train[target_col].values}),
        ],
        ignore_index=True,
    )
    X_comb = prepare_inference_features(combined_train, cfg)
    y_comb = combined_train[target_col].to_numpy()

    best_spec = (
        v1_info["best_model_spec"]
        if v1_info and "best_model_spec" in v1_info
        else cfg["training"]["models"][-1]
    )
    random_state = int(cfg["training"]["random_state"])
    v2_model = build_pipeline(best_spec, numeric_cols, categorical_cols, random_state)
    v2_model.fit(X_comb, y_comb)

    # 4. Compare v1 and v2 on last 30% of later.csv
    X_check = prepare_inference_features(later_check, cfg)
    y_check = later_check[target_col].to_numpy()
    mae_v1_check = float(mean_absolute_error(y_check, v1_model.predict(X_check)))
    mae_v2_check = float(mean_absolute_error(y_check, v2_model.predict(X_check)))

    threshold = float(mon_cfg["promotion_improvement_threshold"])
    promote = mae_v2_check <= mae_v1_check * (1.0 - threshold)
    decision = "promote" if promote else "keep"

    with mlflow.start_run(run_name=f"v2_{best_spec['name']}_retrain") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", best_spec["name"])
        mlflow.log_param("stage", "v2")
        mlflow.log_param("decision", decision)
        mlflow.log_metric("mae_v1_on_check", mae_v1_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_check)
        mlflow.log_metric("mae_later", float(mean_absolute_error(y_later, later_preds_v1)))
        mlflow.sklearn.log_model(
            v2_model,
            name="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    mv2 = mlflow.register_model(f"runs:/{v2_run_id}/model", reg_name)
    client = MlflowClient()
    if promote:
        client.set_registered_model_alias(reg_name, "champion", mv2.version)
        champion_version = int(mv2.version)
        champion_model = v2_model
    else:
        champion_version = 1
        champion_model = v1_model

    model_out = resolve_path(cfg["serving"]["model_path"])
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_model, model_out)

    # 5. Predict holdout_features.csv using @champion
    X_holdout = prepare_inference_features(holdout_df, cfg)
    holdout_preds = np.clip(champion_model.predict(X_holdout), 0.0, None)
    preds_df = pd.DataFrame(
        {
            "record_id": holdout_df[id_col],
            "prediction": np.round(holdout_preds, 4),
        }
    )
    preds_path = resolve_path(data_cfg["predictions_path"])
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(preds_path, index=False)

    # 6. Build and write findings.yaml
    data_issues = run_all_diagnostics(cfg)
    findings = {
        "group_id": proj_cfg["group_id"],
        "problem_id": proj_cfg["problem_id"],
        "data_issues": data_issues,
        "tracking": {
            "experiment_name": mlflow_cfg["experiment_name"],
            "best_run_id": v1_info["best_run_id"] if v1_info else client.get_model_version(reg_name, "1").run_id,
            "registered_model_name": reg_name,
            "champion_version": champion_version,
        },
        "monitoring": {
            "psi": psi_scores,
            "most_drifted_feature": most_drifted,
            "mae_by_group": mae_by_group,
            "worst_served_group": worst_group,
            "mae_v1_on_check": round(mae_v1_check, 4),
            "mae_v2_on_check": round(mae_v2_check, 4),
            "decision": decision,
        },
    }

    findings_path = resolve_path(data_cfg["findings_path"])
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    with findings_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(findings, handle, sort_keys=False)

    # Also update root findings.yaml copy for convenience
    root_findings = PROJECT_ROOT / "findings.yaml"
    with root_findings.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(findings, handle, sort_keys=False)

    return findings


if __name__ == "__main__":
    import json

    print(json.dumps(evaluate_and_retrain(), indent=2))
