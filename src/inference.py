import joblib
import numpy as np
import pandas as pd

from src.config import EOL_SOH, MIN_RUL_HISTORY, MODELS_DIR
from src.features import (CYCLE_FEATURES, RUL_FEATURES, anomaly_features, cycle_features,
                          forecast_soh, rul_features, slope_baseline_rul, soc_inputs)

REQUIRED = ["soc_mlp.joblib", "soh_xgb.joblib", "anomaly_if.joblib", "rul_xgb.joblib"]


def models_ready(models_dir=MODELS_DIR) -> bool:
    return all((models_dir / f).exists() for f in REQUIRED)


class BatteryIntelligence:
    def __init__(self, models_dir=MODELS_DIR):
        if not models_ready(models_dir):
            raise FileNotFoundError("Trained models not found. Run `python run_all.py` first.")
        self.soc_model = joblib.load(models_dir / "soc_mlp.joblib")
        self.soh_model = joblib.load(models_dir / "soh_xgb.joblib")
        self.rul_model = joblib.load(models_dir / "rul_xgb.joblib")
        a = joblib.load(models_dir / "anomaly_if.joblib")
        self.thermal, self.iforest, self.threshold = a["thermal_lr"], a["iforest"], a["threshold"]

    def predict_soc(self, voltage, current, temperature, cycle: int) -> np.ndarray:
        x = soc_inputs(voltage, current, temperature, cycle)
        return np.clip(self.soc_model.predict(x), 0.0, 1.0)

    def predict_soh(self, voltage, current, temperature, cycle: int) -> float:
        feats = pd.DataFrame([cycle_features(voltage, current, temperature, cycle)])[CYCLE_FEATURES]
        return float(self.soh_model.predict(feats)[0])

    def detect_anomalies(self, current, temperature) -> dict:
        f = anomaly_features(current, temperature, self.thermal)
        scores = -self.iforest.score_samples(f)
        flags = (scores > self.threshold) & (f[:, 0] > 0)
        return {"flags": flags, "scores": scores, "excess_heating": f[:, 0]}

    def predict_rul(self, soh_history):
        h = np.asarray(soh_history, dtype=float)
        if len(h) < MIN_RUL_HISTORY:
            return None
        feats = pd.DataFrame([rul_features(h)])[RUL_FEATURES]
        rul = max(float(self.rul_model.predict(feats)[0]), 0.0)
        f = rul_features(h)
        return {"rul_cycles": rul, "eol_cycle_estimate": len(h) + rul,
                "baseline_rul_cycles": slope_baseline_rul(h),
                "fade_per_100_cycles": -100 * f["slope30"], "eol_soh": EOL_SOH}

    @staticmethod
    def forecast(soh_history, horizon: int = 200) -> np.ndarray:
        return forecast_soh(soh_history, horizon)

    def analyze_cycle(self, cycle_df: pd.DataFrame) -> pd.DataFrame:
        v, i, t = cycle_df["voltage_v"], cycle_df["current_a"], cycle_df["temp_c"]
        out = cycle_df[["time_s", "voltage_v", "current_a", "temp_c"]].copy()
        out["soc_pred"] = self.predict_soc(v, i, t, int(cycle_df["cycle"].iloc[0]))
        det = self.detect_anomalies(i, t)
        out["anomaly"], out["anomaly_score"], out["excess_heating"] = (
            det["flags"], det["scores"], det["excess_heating"])
        return out.reset_index(drop=True)