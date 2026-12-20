"""Serve only trusted, locally trained bundles. Joblib files can execute code."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from train import LAGS, X


class Inputs(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class Motion(Inputs):
    altitude_m: float
    speed_mps: float = Field(ge=0)
    prior_speed_mps: float = Field(ge=0)
    climb_mps: float
    prior_climb_mps: float
    interval_s: float = Field(ge=1, le=20)


class Counts(Inputs):
    recent: tuple[int, int, int, int] = Field(
        description="Four complete 15-minute counts, oldest first"
    )


def create_app(folder):
    root = Path(folder)
    report = json.loads((root / "report.json").read_text(encoding="utf8"))
    models = joblib.load(root / "models.joblib")
    api = FastAPI(title="Flight observations | Offline research")

    @api.get("/")
    def home():
        return FileResponse(Path(__file__).with_name("dashboard.html"))

    @api.get("/report")
    def results():
        return report

    @api.get("/health")
    def health():
        return {"demo": report["demo"], "models": sorted(models)}

    @api.post("/predict/motion")
    def motion(m: Motion):
        vector = [
            m.altitude_m,
            m.speed_mps,
            m.climb_mps,
            m.prior_speed_mps,
            m.prior_climb_mps,
            (m.speed_mps - m.prior_speed_mps) / m.interval_s,
            m.interval_s,
        ]
        f = pd.DataFrame([vector], columns=X)
        out = {
            k: float(models[j].predict(f)[0])
            for j, k in [
                ("altitude", "altitude_m_60s"),
                ("speed", "ground_speed_mps_60s"),
                ("climb", "climb_mps_30s"),
            ]
            if j in models
        }
        if "anomaly" in models:
            out["unusualness"] = float(-models["anomaly"].score_samples(f)[0])
        if not out:
            raise HTTPException(409, "No motion models available")
        return {"demo": report["demo"], "forest": out}

    @api.post("/predict/traffic")
    def traffic(c: Counts):
        if min(c.recent) < 0:
            raise HTTPException(422, "Counts cannot be negative")
        if "traffic" not in models:
            raise HTTPException(409, "Not enough traffic history")
        f = pd.DataFrame([c.recent[::-1]], columns=LAGS)
        return {
            "demo": report["demo"],
            "next_15_min": float(models["traffic"].predict(f)[0]),
            "persistence": c.recent[-1],
        }

    return api


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    uvicorn.run(create_app(args.folder), host=args.host, port=8000)
