import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from src.config import (CYCLE_CSV, MODELS_DIR, RAW_CSV, SEED, TEST_BATTERIES, TRAIN_BATTERIES,
                        VAL_BATTERIES, ensure_dirs)
from src.features import CYCLE_FEATURES, build_cycle_table
from src.utils import mae, rmse, update_metrics


def make_model() -> XGBRegressor:
    return XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.04, subsample=0.8,
                        colsample_bytree=0.8, random_state=SEED, n_jobs=-1)


def main() -> None:
    ensure_dirs()
    table = build_cycle_table(pd.read_csv(RAW_CSV))
    fit_ids = TRAIN_BATTERIES + VAL_BATTERIES
    fit = table[table.battery_id.isin(fit_ids)].reset_index(drop=True)
    test = table[table.battery_id.isin(TEST_BATTERIES)].reset_index(drop=True)

    # out-of-fold predictions for training batteries (used later by the RUL model)
    table["soh_pred"] = np.nan
    oof = np.zeros(len(fit))
    for tr, va in GroupKFold(n_splits=4).split(fit, groups=fit["battery_id"]):
        m = make_model().fit(fit.loc[tr, CYCLE_FEATURES], fit.loc[tr, "soh_true"])
        oof[va] = m.predict(fit.loc[va, CYCLE_FEATURES])
    table.loc[table.battery_id.isin(fit_ids), "soh_pred"] = oof

    model = make_model().fit(fit[CYCLE_FEATURES], fit["soh_true"])
    test_pred = model.predict(test[CYCLE_FEATURES])
    table.loc[table.battery_id.isin(TEST_BATTERIES), "soh_pred"] = test_pred

    baseline = LinearRegression().fit(fit[["cycle"]], fit["soh_true"])
    base_pred = baseline.predict(test[["cycle"]])

    metrics = {"xgboost_rmse": rmse(test.soh_true, test_pred), "xgboost_mae": mae(test.soh_true, test_pred),
               "baseline_linear_cycle_rmse": rmse(test.soh_true, base_pred),
               "baseline_linear_cycle_mae": mae(test.soh_true, base_pred),
               "test_batteries": TEST_BATTERIES}
    update_metrics("soh", metrics)
    print("SOH:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

    table["split"] = np.where(table.battery_id.isin(TEST_BATTERIES), "test", "train")
    table.to_csv(CYCLE_CSV, index=False)
    joblib.dump(model, MODELS_DIR / "soh_xgb.joblib")


if __name__ == "__main__":
    main()