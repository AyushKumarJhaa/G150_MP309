"""Data cleaning and feature preparation utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd


def clean_training_data(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Apply reproducible cleaning fixes to raw training data.

    Fixes applied:
    1. Drop leaking columns (e.g., duration_from_phone_bill).
    2. Convert Team Gamma's queue_wait_sec from minutes to seconds (x60).
    3. Replace sentinel hour=9999 with median valid hour.
    4. Replace stuck-sensor previous_calls readings (2026-02-28..2026-03-14) with valid median.
    5. Remove duplicate rows if present.
    """
    cleaned = df.copy()
    clean_cfg = params["cleaning"]
    proj_cfg = params["project"]
    date_col = proj_cfg["date_column"]
    group_col = proj_cfg["group_column"]

    # 1. Drop leaking columns
    leaking = [c for c in clean_cfg.get("leaking_columns", []) if c in cleaned.columns]
    if leaking:
        cleaned = cleaned.drop(columns=leaking)

    # 2. Fix unit mixup in training data
    mixup = clean_cfg.get("unit_mixup")
    if mixup and mixup["column"] in cleaned.columns and group_col in cleaned.columns:
        mask = cleaned[group_col] == mixup["group_value"]
        cleaned.loc[mask, mixup["column"]] = cleaned.loc[mask, mixup["column"]] * float(mixup["factor"])

    # 3. Replace sentinel value with median of valid entries
    sentinel = clean_cfg.get("sentinel")
    if sentinel and sentinel["column"] in cleaned.columns:
        col = sentinel["column"]
        val = sentinel["value"]
        valid_mask = cleaned[col] != val
        fill_val = float(cleaned.loc[valid_mask, col].median())
        cleaned[col] = cleaned[col].astype(float)
        cleaned.loc[~valid_mask, col] = round(fill_val)

    # 4. Replace stuck sensor readings with median of non-stuck dates
    stuck = clean_cfg.get("stuck_sensor")
    if stuck and stuck["column"] in cleaned.columns and date_col in cleaned.columns:
        col = stuck["column"]
        stuck_mask = (cleaned[date_col] >= stuck["start_date"]) & (
            cleaned[date_col] <= stuck["end_date"]
        )
        if (~stuck_mask).any():
            fill_val = float(cleaned.loc[~stuck_mask, col].median())
            cleaned[col] = cleaned[col].astype(float)
            cleaned.loc[stuck_mask, col] = round(fill_val)

    # 5. Drop exact duplicates
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def prepare_inference_features(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Select the exact model input feature columns in canonical order."""
    feat_cfg = params["features"]
    feature_cols = list(feat_cfg["numeric"]) + list(feat_cfg["categorical"])
    return df[feature_cols].copy()
