"""FastAPI service.

Run:  python3 -m uvicorn cashflow.api:app --reload   (uvicorn optional)
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .ap import POLICIES
from .behaviour import PaymentModel
from .forecast import Scenario, run_forecast
from .io import load_inputs
from .scenarios import monte_carlo

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"

app = FastAPI(title="13-Week Cash Flow Forecast API", version="1.0.0",
              description="Demo service for a fictional client. Synthetic data; not financial advice.")


class ScenarioIn(BaseModel):
    name: str = "Custom"
    customer_delay_days: dict[str, int] = Field(default_factory=dict)
    all_delay_days: int = Field(0, ge=-60, le=120)
    pipeline_scale: float = Field(1.0, ge=0, le=5)
    pipeline_prob_scale: float = Field(1.0, ge=0, le=5)
    disbursement_scale: float = Field(1.0, ge=0, le=5)
    ap_policy: str = "due"
    monte_carlo_sims: int = Field(0, ge=0, le=20000)
    seed: int = 7


def _load():
    data_dir = Path(os.environ.get("CASHFLOW_DATA_DIR", DEFAULT_DATA))
    inputs = load_inputs(data_dir)
    return inputs, PaymentModel().fit(inputs.ar_paid_history)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/forecast")
def forecast(body: ScenarioIn) -> dict:
    if body.ap_policy not in POLICIES:
        raise HTTPException(status_code=422, detail=f"ap_policy must be one of {POLICIES}")
    inputs, model = _load()
    unknown = set(body.customer_delay_days) - set(inputs.customers["customer_id"])
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown customers: {sorted(unknown)}")
    sc = Scenario(body.name, dict(body.customer_delay_days), body.all_delay_days, body.pipeline_scale,
                  body.pipeline_prob_scale, body.disbursement_scale, body.ap_policy)
    fr = run_forecast(inputs, model, sc)
    weeks = []
    for i, lab in enumerate(fr.labels):
        weeks.append({
            "week": lab,
            "opening": round(float(fr.rf["opening"][i]), 2),
            "receipts": {k: round(float(v[i]), 2) for k, v in fr.receipts.items()},
            "disbursements": {**{k: round(float(v[i]), 2) for k, v in fr.disbursements.items()},
                              "Credit line interest": round(float(fr.rf["interest"][i]), 2)},
            "draw": round(float(fr.rf["draw"][i]), 2),
            "repay": round(float(fr.rf["repay"][i]), 2),
            "closing": round(float(fr.rf["closing"][i]), 2),
            "credit_balance": round(float(fr.rf["drawn_close"][i]), 2),
            "alert": fr.flags[i],
        })
    resp = {"as_of": str(fr.as_of.date()), "summary": fr.summary(), "weeks": weeks}
    if body.monte_carlo_sims:
        mc = monte_carlo(inputs, model, sc, n_sims=body.monte_carlo_sims, seed=body.seed)
        resp["monte_carlo"] = {k: [round(float(x), 2) for x in v] for k, v in mc.bands("net_position").items()}
    return resp
