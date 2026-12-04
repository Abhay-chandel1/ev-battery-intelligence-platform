import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.config import DT_S, EOL_SOH, Q_NOM_AH, WINDOW

V_MID, V_SCALE, I_SCALE, T_SCALE, CYC_SCALE = 3.7, 0.4, 2.0, 5.0, 600.0

CYCLE_FEATURES = ["cycle", "ah_window", "v_mean", "v_std", "v_min", "v0", "i0", "i_mean",
                  "t_rel_max", "t_rel_mean"]
RUL_FEATURES = ["cycle", "soh_now", "slope30", "curv60", "fade_so_far"]


# ---------------- SOC ----------------
def soc_inputs(v, i, t, cycle: int, window: int = WINDOW) -> np.ndarray:
    """Causal windows of [voltage, current, temp rise, cycle] -> (n, window*4)."""
    v, i, t = (np.asarray(a, dtype=float) for a in (v, i, t))
    x = np.stack([(v - V_MID) / V_SCALE, i / I_SCALE, (t - t[0]) / T_SCALE,
                  np.full_like(v, cycle / CYC_SCALE)], axis=1)
    padded = np.concatenate([np.repeat(x[:1], window - 1, axis=0), x], axis=0)
    w = sliding_window_view(padded, (window, x.shape[1]))[:, 0]
    return w.reshape(len(x), -1).astype(np.float32)


def coulomb_counting_soc(i, q_ah: float = Q_NOM_AH, soc0: float = 1.0) -> np.ndarray:
    i = np.asarray(i, dtype=float)
    return soc0 - (np.cumsum(i) - i) * DT_S / 3600.0 / q_ah


# ---------------- SOH ----------------
def cycle_features(v, i, t, cycle: int) -> dict:
    v, i, t = (np.asarray(a, dtype=float) for a in (v, i, t))
    ah = (np.cumsum(i) - i) * DT_S / 3600.0
    hi, lo = np.flatnonzero(v <= 4.0), np.flatnonzero(v <= 3.7)
    ah_window = np.nan                       # partial capacity between 4.0 V and 3.7 V
    if len(hi) and len(lo) and lo[0] > hi[0]:
        ah_window = ah[lo[0]] - ah[hi[0]]
    t_rel = t - t[0]
    return dict(cycle=cycle, ah_window=ah_window, v_mean=v.mean(), v_std=v.std(),
                v_min=v.min(), v0=v[0], i0=i[0], i_mean=i.mean(),
                t_rel_max=t_rel.max(), t_rel_mean=t_rel.mean())


def build_cycle_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (b, c), g in df.groupby(["battery_id", "cycle"], sort=True):
        f = cycle_features(g["voltage_v"], g["current_a"], g["temp_c"], int(c))
        f.update(battery_id=int(b), soh_true=float(g["soh_true"].iloc[0]),
                 capacity_ah=float(g["capacity_ah"].iloc[0]), has_fault=int(g["is_anomaly"].max()))
        rows.append(f)
    table = pd.DataFrame(rows)
    eol = table[table.soh_true <= EOL_SOH].groupby("battery_id")["cycle"].min().rename("eol_cycle")
    table = table.merge(eol, on="battery_id", how="left")
    table["rul"] = (table["eol_cycle"] - table["cycle"]).clip(lower=0)
    return table


# ---------------- RUL ----------------
def rul_features(soh_hist) -> dict:
    h = np.asarray(soh_hist, dtype=float)
    w30 = h[-30:]
    slope30 = np.polyfit(np.arange(len(w30)), w30, 1)[0]
    w60 = h[-60:]
    curv60 = np.polyfit(np.arange(len(w60)), w60, 2)[0] if len(w60) >= 10 else 0.0
    return dict(cycle=len(h), soh_now=float(h[-5:].mean()), slope30=float(slope30),
                curv60=float(curv60), fade_so_far=float(h[:5].mean() - h[-5:].mean()))


def forecast_soh(soh_hist, horizon: int = 200) -> np.ndarray:
    h = np.asarray(soh_hist, dtype=float)[-60:]
    coef = np.polyfit(np.arange(len(h)), h, 2)
    future = np.polyval(coef, np.arange(len(h), len(h) + horizon))
    return np.minimum.accumulate(np.clip(future, 0.4, 1.1))


def slope_baseline_rul(soh_hist, cap: int = 500) -> float:
    f = rul_features(soh_hist)
    if f["slope30"] >= -1e-6:
        return float(cap)
    return float(np.clip((f["soh_now"] - EOL_SOH) / -f["slope30"], 0, cap))


# ---------------- Thermal anomalies ----------------
def anomaly_base(i, t):
    i, t = np.asarray(i, dtype=float), np.asarray(t, dtype=float)
    t_rel = t - t[0]
    dT = np.diff(t, prepend=t[0])
    heat_prev = np.concatenate([[i[0]], i[:-1]]) ** 2
    trel_prev = np.concatenate([[0.0], t_rel[:-1]])
    return dT, heat_prev, trel_prev, t_rel


def anomaly_features(i, t, thermal_lr) -> np.ndarray:
    """Excess heating vs a healthy thermal model, averaged over 8 and 3 samples (noise
    of a rolling mean of dT shrinks with the window)."""
    dT, heat, trel_prev, _ = anomaly_base(i, t)
    resid = pd.Series(dT - thermal_lr.predict(np.column_stack([heat, trel_prev])))
    return np.column_stack([resid.rolling(8, min_periods=1).mean().to_numpy(),
                            resid.rolling(3, min_periods=1).mean().to_numpy()])