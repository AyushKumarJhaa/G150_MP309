"""Programmatic detection of the seven dataset quality issues in train.csv."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.mp309.config import load_params, resolve_path

UNIT_FACTORS = (10, 12, 60, 100, 1000)
KNOWN_SENTINELS = (-9999, -999, -1, 999, 9999, 99999)


def detect_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    corr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Detect columns absent from holdout_features that strongly leak the target."""
    extra_cols = [
        col for col in train_df.columns
        if col not in holdout_df.columns and col != target_col
    ]
    for col in extra_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            corr = abs(float(train_df[col].corr(train_df[target_col])))
            if corr >= corr_threshold:
                return {"present": True, "column": col}
    return {"present": False, "column": None}


def detect_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str,
    numeric_cols: list[str],
) -> dict[str, Any]:
    """Detect a numeric column recorded in a different unit for one group."""
    for col in numeric_cols:
        medians = train_df.groupby(group_col)[col].median()
        if len(medians) < 2:
            continue
        overall_ref = medians.median()
        for group_val, val in medians.items():
            others_med = medians.drop(index=group_val).median()
            if others_med == 0 or val == 0:
                continue
            ratio = max(others_med / val, val / others_med)
            if ratio >= 8.0:
                nearest_factor = min(UNIT_FACTORS, key=lambda f: abs(ratio - f))
                if abs(ratio - nearest_factor) / nearest_factor <= 0.25:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(group_val),
                        "factor": int(nearest_factor),
                    }
    return {"present": False, "column": None, "group_value": None, "factor": None}


def detect_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    min_count: int = 5,
) -> dict[str, Any]:
    """Detect repeated impossible sentinel codes in numeric columns."""
    for col in numeric_cols:
        series = train_df[col]
        counts = series.value_counts()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = max(float(q3 - q1), 1.0)
        for sentinel in KNOWN_SENTINELS:
            cnt = int(counts.get(sentinel, 0))
            if cnt >= min_count and (sentinel < q1 - 3 * iqr or sentinel > q3 + 3 * iqr):
                return {"present": True, "column": col, "value": int(sentinel), "count": cnt}
    return {"present": False, "column": None, "value": None, "count": None}


def detect_duplicate_rows(train_df: pd.DataFrame, id_col: str) -> dict[str, Any]:
    """Detect exact duplicate rows (or duplicate feature+target rows)."""
    exact_dups = int(train_df.duplicated().sum())
    if exact_dups > 0:
        return {"present": True, "count": exact_dups}
    feature_cols = [c for c in train_df.columns if c != id_col]
    content_dups = int(train_df.duplicated(subset=feature_cols).sum())
    if content_dups > 0:
        return {"present": True, "count": content_dups}
    return {"present": False, "count": None}


def detect_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str,
    id_col: str,
    numeric_cols: list[str],
    min_run_rows: int = 15,
    min_run_days: int = 3,
) -> dict[str, Any]:
    """Detect prolonged consecutive identical readings over multiple days."""
    ordered = train_df.sort_values([date_col, id_col]).reset_index(drop=True)
    for col in numeric_cols:
        series = ordered[col]
        run_ids = (series != series.shift()).cumsum()
        grouped = ordered.groupby(run_ids).agg(
            count=(col, "size"),
            start_date=(date_col, "min"),
            end_date=(date_col, "max"),
        )
        grouped["days"] = (
            pd.to_datetime(grouped["end_date"]) - pd.to_datetime(grouped["start_date"])
        ).dt.days + 1
        stuck = grouped[(grouped["count"] >= min_run_rows) & (grouped["days"] >= min_run_days)]
        if not stuck.empty:
            top = stuck.sort_values("count", ascending=False).iloc[0]
            return {
                "present": True,
                "column": col,
                "start_date": str(top["start_date"]),
                "end_date": str(top["end_date"]),
            }
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def detect_target_typos(train_df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    """Detect target values recorded 10x too large separated by a large gap."""
    median_val = float(train_df[target_col].median())
    if median_val <= 0:
        return {"present": False, "count": None}
    outliers = train_df[train_df[target_col] >= 5.0 * median_val]
    if not outliers.empty:
        return {"present": True, "count": int(len(outliers))}
    return {"present": False, "count": None}


def detect_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Detect inconsistent category spellings relative to clean later data."""
    for col in categorical_cols:
        train_levels = set(train_df[col].dropna().astype(str).unique())
        later_levels = set(later_df[col].dropna().astype(str).unique())
        extra = train_levels - later_levels
        normalized = {re.sub(r"[^a-z0-9]+", "", v.strip().lower()) for v in train_levels}
        if extra or len(normalized) < len(train_levels):
            return {
                "present": True,
                "column": col,
                "true_levels": int(len(later_levels)),
            }
    return {"present": False, "column": None, "true_levels": None}


def run_all_diagnostics(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run all seven data quality checks and return structured findings."""
    cfg = params or load_params()
    data_cfg = cfg["data"]
    proj_cfg = cfg["project"]
    feat_cfg = cfg["features"]

    train_df = pd.read_csv(resolve_path(data_cfg["raw_train_path"]))
    later_df = pd.read_csv(resolve_path(data_cfg["raw_later_path"]))
    holdout_df = pd.read_csv(resolve_path(data_cfg["holdout_path"]))

    numeric_cols = list(feat_cfg["numeric"])
    cat_cols = list(feat_cfg["categorical"])
    target_col = proj_cfg["target_column"]
    group_col = proj_cfg["group_column"]
    date_col = proj_cfg["date_column"]
    id_col = proj_cfg["id_column"]

    return {
        "leaking_column": detect_leaking_column(train_df, holdout_df, target_col),
        "unit_mixup": detect_unit_mixup(train_df, group_col, numeric_cols),
        "sentinel_value": detect_sentinel_value(train_df, numeric_cols),
        "duplicate_rows": detect_duplicate_rows(train_df, id_col),
        "stuck_sensor": detect_stuck_sensor(train_df, date_col, id_col, numeric_cols),
        "target_typos": detect_target_typos(train_df, target_col),
        "spelling_variants": detect_spelling_variants(train_df, later_df, cat_cols),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_all_diagnostics(), indent=2))
