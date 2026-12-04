import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.config import CYCLE_CSV, MIN_RUL_HISTORY, MODELS_DIR, SEED, TEST_BATTERIES, ensure_dirs
from src.features import RUL_FEATURES, rul_features, slope_baseline_rul
from src.utils import mae, rmse, update_metrics


def build_samples(table: pd.DataFrame, batteries) -> pd.DataFrame:
    rows = []
    for b in batteries:
        d = table[table.battery_id == b].sort_values("cycle")
        soh, rul = d["soh_pred"].to_numpy(), d["rul"].to_numpy()
        for k in range(MIN_RUL_HISTORY, len(d)):
            if rul[k] <= 0:
                break
            f = rul_features(soh[: k + 1])
            f.update(battery_id=b, rul=float(rul[k]), baseline=slope_baseline_rul(soh[: k + 1]))
            rows.append(f)
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    table = pd.read_csv(CYCLE_CSV)
    train_ids = sorted(set(table.battery_id) - set(TEST_BATTERIES))
    tr, te = build_samples(table, train_ids), build_samples(table, TEST_BATTERIES)

    model = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.04, subsample=0.8,
                         colsample_bytree=0.9, random_state=SEED, n_jobs=-1)
    model.fit(tr[RUL_FEATURES], tr["rul"])
    pred = np.clip(model.predict(te[RUL_FEATURES]), 0, None)

    metrics = {"xgboost_mae_cycles": mae(te.rul, pred), "xgboost_rmse_cycles": rmse(te.rul, pred),
               "baseline_slope_mae_cycles": mae(te.rul, te.baseline),
               "baseline_slope_rmse_cycles": rmse(te.rul, te.baseline),
               "test_batteries": TEST_BATTERIES}
    update_metrics("rul", metrics)
    print("RUL:", {k: round(v, 2) if isinstance(v, float) else v for k, v in metrics.items()})
    joblib.dump(model, MODELS_DIR / "rul_xgb.joblib")


if __name__ == "__main__":
    main()