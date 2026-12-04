from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.inference import BatteryIntelligence

app = FastAPI(title="EV Battery Intelligence API", version="1.0.0")
_engine = None


def engine() -> BatteryIntelligence:
    global _engine
    if _engine is None:
        try:
            _engine = BatteryIntelligence()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return _engine


class CycleSignals(BaseModel):
    voltage: list[float] = Field(min_length=2)
    current: list[float] = Field(min_length=2)
    temperature: list[float] = Field(min_length=2)
    cycle: int = Field(ge=1)

    @model_validator(mode="after")
    def same_length(self):
        if not (len(self.voltage) == len(self.current) == len(self.temperature)):
            raise ValueError("voltage, current and temperature must have the same length")
        return self


class ThermalSignals(BaseModel):
    current: list[float] = Field(min_length=2)
    temperature: list[float] = Field(min_length=2)

    @model_validator(mode="after")
    def same_length(self):
        if len(self.current) != len(self.temperature):
            raise ValueError("current and temperature must have the same length")
        return self


class SohHistory(BaseModel):
    soh_history: list[float] = Field(min_length=1)


@app.get("/health")
def health():
    try:
        engine()
        return {"status": "ok", "models_loaded": True}
    except HTTPException:
        return {"status": "degraded", "models_loaded": False}


@app.post("/predict/soc")
def predict_soc(s: CycleSignals):
    soc = engine().predict_soc(s.voltage, s.current, s.temperature, s.cycle)
    return {"soc": soc.round(4).tolist(), "final_soc": float(soc[-1])}


@app.post("/predict/soh")
def predict_soh(s: CycleSignals):
    return {"soh": round(engine().predict_soh(s.voltage, s.current, s.temperature, s.cycle), 4)}


@app.post("/detect/anomaly")
def detect_anomaly(s: ThermalSignals):
    d = engine().detect_anomalies(s.current, s.temperature)
    return {"anomaly_detected": bool(d["flags"].any()),
            "flagged_samples": [int(k) for k in d["flags"].nonzero()[0]],
            "scores": d["scores"].round(4).tolist()}


@app.post("/predict/rul")
def predict_rul(h: SohHistory):
    out = engine().predict_rul(h.soh_history)
    if out is None:
        raise HTTPException(status_code=422, detail="Need at least 30 cycles of SOH history.")
    return {k: round(v, 3) for k, v in out.items()}