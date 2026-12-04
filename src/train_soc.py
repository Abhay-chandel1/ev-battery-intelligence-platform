import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from src.config import (MODELS_DIR, RAW_CSV, SEED, TEST_BATTERIES, TRAIN_BATTERIES,
                        VAL_BATTERIES, ensure_dirs)
from src.features import coulomb_counting_soc, soc_inputs
from src.utils import mae, rmse, update_metrics


def build_xy(df: pd.DataFrame, batteries, stride: int = 1):
    xs, ys = [], []
    for (_, cyc), g in df[df.battery_id.isin(batteries)].groupby(["battery_id", "cycle"]):
        x = soc_inputs(g.voltage_v, g.current_a, g.temp_c, int(cyc))
        xs.append(x[::stride])
        ys.append(g.soc_true.to_numpy()[::stride])
    return np.concatenate(xs), np.concatenate(ys)


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(RAW_CSV)
    x_tr, y_tr = build_xy(df, TRAIN_BATTERIES + VAL_BATTERIES, stride=2)
    x_te, y_te = build_xy(df, TEST_BATTERIES)

    model = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                         learning_rate_init=1e-3, batch_size=512, max_iter=60,
                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=6,
                         random_state=SEED)
    model.fit(x_tr, y_tr)
    pred = np.clip(model.predict(x_te), 0, 1)

    cc = np.concatenate([coulomb_counting_soc(g.current_a.to_numpy())
                         for _, g in df[df.battery_id.isin(TEST_BATTERIES)].groupby(["battery_id", "cycle"])])

    metrics = {"mlp_mae": mae(y_te, pred), "mlp_rmse": rmse(y_te, pred),
               "coulomb_counting_mae": mae(y_te, cc), "coulomb_counting_rmse": rmse(y_te, cc),
               "test_batteries": TEST_BATTERIES}
    update_metrics("soc", metrics)
    print("SOC:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    joblib.dump(model, MODELS_DIR / "soc_mlp.joblib")


if __name__ == "__main__":
    main()