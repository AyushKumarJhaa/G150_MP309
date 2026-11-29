"""Unit and API tests for MP309 (self-contained, no external CSV dependency)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import _state, app
from src.mp309.cleaning import clean_training_data
from src.mp309.config import load_params
from src.mp309.diagnostics import (
    detect_duplicate_rows,
    detect_leaking_column,
    detect_sentinel_value,
    detect_stuck_sensor,
    detect_unit_mixup,
)
from src.mp309.monitoring import compute_psi
from src.mp309.train import build_pipeline


def _make_synthetic_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    teams = ["Team Alpha", "Team Beta", "Team Gamma"]
    langs = ["hindi", "english", "regional"]
    dates = pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()
    handle = rng.uniform(5.0, 20.0, size=n)
    wait = np.full(n, 300.0) + rng.uniform(-20.0, 20.0, size=n)
    df = pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(n)],
            "date": dates,
            "queue_wait_sec": wait,
            "agent_exp_months": rng.integers(5, 60, size=n),
            "previous_calls": rng.integers(0, 10, size=n),
            "issue_count": rng.integers(1, 5, size=n),
            "hour": rng.integers(8, 22, size=n),
            "caller_age": rng.integers(18, 75, size=n),
            "language": [langs[i % 3] for i in range(n)],
            "team": [teams[i % 3] for i in range(n)],
            "duration_from_phone_bill": handle + 0.05,
            "handle_min": handle,
        }
    )
    # Inject unit mixup for Team Gamma (divide by 60)
    gamma_mask = df["team"] == "Team Gamma"
    df.loc[gamma_mask, "queue_wait_sec"] = df.loc[gamma_mask, "queue_wait_sec"] / 60.0
    # Inject sentinel in hour
    df.loc[0:5, "hour"] = 9999
    # Inject stuck sensor
    df.loc[10:25, "previous_calls"] = 2
    return df


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_and_client_validation_rules(caplog) -> None:
    params = load_params()
    df = _make_synthetic_df(30)
    cleaned = clean_training_data(df, params)
    feats = list(params["features"]["numeric"]) + list(params["features"]["categorical"])
    pipe = build_pipeline(
        {"name": "ridge", "alpha": 1.0},
        list(params["features"]["numeric"]),
        list(params["features"]["categorical"]),
        random_state=42,
    )
    pipe.fit(cleaned[feats], cleaned["handle_min"])

    prev_model = _state["model"]
    _state["model"] = pipe
    try:
        client = TestClient(app)
        valid_payload = {
            "queue_wait_sec": 240.0,
            "agent_exp_months": 36,
            "previous_calls": 2,
            "issue_count": 3,
            "hour": 14,
            "caller_age": 40,
            "language": "hindi",
            "team": "Team Alpha",
        }
        with caplog.at_level(logging.INFO, logger="mp309.api"):
            ok_resp = client.post("/predict", json=valid_payload)
        assert ok_resp.status_code == 200
        assert isinstance(ok_resp.json()["prediction"], float)

        # Rule 1: agent_exp_months > 150 must return 422
        bad_exp = dict(valid_payload, agent_exp_months=151)
        assert client.post("/predict", json=bad_exp).status_code == 422

        # Rule 2: previous_calls < 0 must return 422
        bad_calls = dict(valid_payload, previous_calls=-1)
        assert client.post("/predict", json=bad_calls).status_code == 422
    finally:
        _state["model"] = prev_model


def test_diagnostics_detects_injected_issues() -> None:
    df = _make_synthetic_df(30)
    holdout = df.drop(columns=["duration_from_phone_bill", "handle_min"])
    assert detect_leaking_column(df, holdout, "handle_min") == {
        "present": True,
        "column": "duration_from_phone_bill",
    }
    mixup = detect_unit_mixup(df, "team", ["queue_wait_sec", "agent_exp_months"])
    assert mixup == {
        "present": True,
        "column": "queue_wait_sec",
        "group_value": "Team Gamma",
        "factor": 60,
    }
    sentinel = detect_sentinel_value(df, ["queue_wait_sec", "hour"])
    assert sentinel == {"present": True, "column": "hour", "value": 9999, "count": 6}
    assert detect_duplicate_rows(df, "record_id") == {"present": False, "count": None}
    stuck = detect_stuck_sensor(df, "date", "record_id", ["previous_calls"], min_run_rows=10)
    assert stuck["present"] is True
    assert stuck["column"] == "previous_calls"


def test_clean_training_data_fixes_anomalies() -> None:
    params = load_params()
    df = _make_synthetic_df(30)
    cleaned = clean_training_data(df, params)
    assert "duration_from_phone_bill" not in cleaned.columns
    assert (cleaned["hour"] != 9999).all()
    gamma_mean = cleaned.loc[cleaned["team"] == "Team Gamma", "queue_wait_sec"].mean()
    assert gamma_mean > 50.0


def test_compute_psi_detects_shift() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 60, size=500)
    same = rng.uniform(0, 60, size=500)
    shifted = rng.uniform(30, 90, size=500)
    assert compute_psi(base, same, bins=10) < 0.1
    assert compute_psi(base, shifted, bins=10) > 0.5
