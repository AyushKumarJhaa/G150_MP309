"""End-to-end orchestrator for training, monitoring, retraining, and holdout scoring."""

from __future__ import annotations

import json

from src.mp309.config import load_params
from src.mp309.monitoring import evaluate_and_retrain
from src.mp309.train import train_v1


def main() -> None:
    params = load_params()
    v1_info = train_v1(params)
    findings = evaluate_and_retrain(params, v1_info=v1_info)
    print(json.dumps({"v1": {k: v for k, v in v1_info.items() if k != "best_model_spec"}, "findings": findings}, indent=2))


if __name__ == "__main__":
    main()
