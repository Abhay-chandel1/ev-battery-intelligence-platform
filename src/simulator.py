"""Synthetic EV battery data: capacity fade, OCV + RC voltage, I^2R thermal model,
regenerative-braking pulses and injected thermal faults."""
import numpy as np
import pandas as pd

from src.config import (DT_S, EOL_SOH, N_BATTERIES, P_FAULT, Q_NOM_AH, RAW_CSV,
                        SEED, SOC_CUTOFF, ensure_dirs)

R0 = 0.06       # fresh-cell resistance (ohm)
RP = 0.03       # polarisation resistance (ohm)
TAU_P = 60.0    # polarisation time constant (s)
C_TH = 50.0     # thermal capacitance (J/K)
H_COOL = 0.12   # cooling to ambient (W/K)
MAX_STEPS = 400

COLUMNS = ["battery_id", "cycle", "step", "time_s", "voltage_v", "current_a", "temp_c",
           "ambient_c", "soc_true", "soh_true", "capacity_ah", "is_anomaly"]


def ocv(soc):
    return 3.2 + 1.2 * soc - 0.2 * soc ** 2


def simulate_battery(battery_id: int, rng: np.random.Generator) -> pd.DataFrame:
    n_eol = int(rng.integers(350, 550))
    p = rng.uniform(1.1, 1.5)
    phase = rng.uniform(0, 2 * np.pi)
    rows, k, eol_k = [], 0, None

    while True:
        k += 1
        soh = 1.0 - 0.32 * (k / n_eol) ** p + rng.normal(0, 0.002)
        cap = Q_NOM_AH * soh
        r = R0 * (1 + 2.5 * (1 - soh))                       # resistance grows with age
        t_amb = 25 + 6 * np.sin(2 * np.pi * k / 120 + phase) + rng.normal(0, 1)

        # drive-cycle-like current with regen braking pulses (negative current)
        base = rng.uniform(0.8, 1.2) * Q_NOM_AH
        noise = np.convolve(rng.normal(size=MAX_STEPS + 4), np.ones(5) / 5, mode="valid")[:MAX_STEPS]
        cur = base * (1 + 0.3 * noise / noise.std())
        regen = rng.random(MAX_STEPS) < 0.03
        regen[:3] = False
        cur[regen] = -0.4 * base

        # optional injected thermal fault
        fault = k >= 20 and rng.random() < P_FAULT
        f0 = f1 = -1
        extra = 0.0
        if fault:
            f0 = int(rng.integers(20, 60))
            f1 = f0 + int(rng.integers(15, 30))
            extra = rng.uniform(0.4, 0.9)

        nv, ni, nt = rng.normal(size=(3, MAX_STEPS))
        soc, vp, temp = 1.0, 0.0, t_amb + rng.normal(0, 0.5)

        for s in range(MAX_STEPS):
            i = cur[s]
            is_f = f0 <= s < f1
            v = ocv(soc) - i * r - vp
            rows.append((battery_id, k, s, s * DT_S, v + 0.004 * nv[s], i + 0.02 * ni[s],
                         temp + 0.15 * nt[s], t_amb, soc, soh, cap, int(is_f)))
            soc -= i * DT_S / 3600.0 / cap
            vp += DT_S / TAU_P * (i * RP - vp)
            temp += DT_S / C_TH * (i * i * r + (extra if is_f else 0.0) - H_COOL * (temp - t_amb))
            if soc <= SOC_CUTOFF:
                break

        if eol_k is None and soh <= EOL_SOH:
            eol_k = k
        if eol_k is not None and k >= eol_k + 20:
            break

    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> pd.DataFrame:
    ensure_dirs()
    frames = []
    for b in range(N_BATTERIES):
        frames.append(simulate_battery(b, np.random.default_rng(SEED + b)))
        print(f"  battery {b}: {frames[-1]['cycle'].max()} cycles")
    df = pd.concat(frames, ignore_index=True).round(4)
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved {len(df):,} rows to {RAW_CSV}")
    return df


if __name__ == "__main__":
    main()