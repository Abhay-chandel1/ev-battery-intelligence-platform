
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_CSV = RAW_DIR / "battery_timeseries.csv"
CYCLE_CSV = PROC_DIR / "cycle_table.csv"
METRICS_JSON = REPORTS_DIR / "metrics.json"

SEED = 42
Q_NOM_AH = 2.0        # nominal capacity (Ah)
EOL_SOH = 0.70        # end of life = 70 % capacity
DT_S = 30             # sampling interval (s)
SOC_CUTOFF = 0.10
P_FAULT = 0.08        # chance a cycle contains a thermal fault

WINDOW = 15           # samples fed to the SOC network
MIN_RUL_HISTORY = 30  # cycles of SOH history before RUL is predicted

# Split by battery, never by row (no leakage)
N_BATTERIES = 10
TRAIN_BATTERIES = list(range(0, 7))
VAL_BATTERIES = [7]
TEST_BATTERIES = [8, 9]


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROC_DIR, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)