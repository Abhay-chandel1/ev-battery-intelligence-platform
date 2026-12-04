import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

from src.config import (MODELS_DIR, RAW_CSV, SEED, TEST_BATTERIES, TRAIN_BATTERIES,
                        VAL_BATTERIES, ensure_dirs)
from src.features import anomaly_base, anomaly_features
from src.utils import update_metrics

QUANTILE = 0.995
TOLERANCE = 6   # samples of allowed detection delay


def cycles(df, batteries):
    for (b, c), g in df[df.battery_id.isin(batteries)].groupby(["battery_id", "cycle"]):
        yield b, c, g


def prf(truth, tol_truth, flag):
    tp = int(((flag == 1) & (tol_truth == 1)).sum())
    fp = int(((flag == 1) & (tol_truth == 0)).sum())
    fn = int(((flag == 0) & (truth == 1)).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(RAW_CSV)
    fit_ids = TRAIN_BATTERIES + VAL_BATTERIES
    healthy = [g for _, _, g in cycles(df, fit_ids) if g.is_anomaly.max() == 0]

    # 1) thermal model fitted on healthy cycles only
    X, y = [], []
    for g in healthy:
        dT, heat, trel_prev, _ = anomaly_base(g.current_a, g.temp_c)
        X.append(np.column_stack([heat, trel_prev]))
        y.append(dT)
    thermal = LinearRegression().fit(np.concatenate(X), np.concatenate(y))

    # 2) Isolation Forest on healthy residual-heating features
    f_train = np.concatenate([anomaly_features(g.current_a, g.temp_c, thermal) for g in healthy])
    iforest = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(f_train)
    thr = float(np.quantile(-iforest.score_samples(f_train), QUANTILE))
    t_thr = float(np.quantile(np.concatenate([anomaly_base(g.current_a, g.temp_c)[3] for g in healthy]),
                              QUANTILE))

    # 3) evaluate on held-out batteries vs a static temperature threshold
    truth, tol_truth, flags, base_flags = [], [], [], []
    events, fa_ml, n_healthy = [], 0, 0
    for _, _, g in cycles(df, TEST_BATTERIES):
        f = anomaly_features(g.current_a, g.temp_c, thermal)
        flag = ((-iforest.score_samples(f) > thr) & (f[:, 0] > 0)).astype(int)
        a = g.is_anomaly.to_numpy()
        truth.append(a)
        tol_truth.append(pd.Series(a).rolling(TOLERANCE + 1, min_periods=1).max().to_numpy())
        flags.append(flag)
        base_flags.append((anomaly_base(g.current_a, g.temp_c)[3] > t_thr).astype(int))
        if a.max() == 1:
            events.append(int(flag[a == 1].max()))
        else:
            n_healthy += 1
            fa_ml += int(flag.max())
    truth, tol_truth, flags, base_flags = map(np.concatenate, (truth, tol_truth, flags, base_flags))
    p, r, f1 = prf(truth, tol_truth, flags)
    bp, br, bf1 = prf(truth, tol_truth, base_flags)

    metrics = {"step_precision": p, "step_recall": r, "step_f1": f1,
               "event_recall": float(np.mean(events)), "n_fault_events_test": len(events),
               "false_alarm_cycle_rate": fa_ml / max(n_healthy, 1),
               "baseline_static_threshold_f1": bf1}
    update_metrics("anomaly", metrics)
    print("Anomaly:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    joblib.dump({"thermal_lr": thermal, "iforest": iforest, "threshold": thr},
                MODELS_DIR / "anomaly_if.joblib")


if __name__ == "__main__":
    main()