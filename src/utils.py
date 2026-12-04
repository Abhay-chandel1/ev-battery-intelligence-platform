import json

import numpy as np

from src.config import METRICS_JSON, ensure_dirs


def update_metrics(section: str, values: dict) -> None:
    ensure_dirs()
    data = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    data[section] = values
    METRICS_JSON.write_text(json.dumps(data, indent=2))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))