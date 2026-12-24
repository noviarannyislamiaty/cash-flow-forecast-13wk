"""Scenario engine and Monte Carlo simulation of collection timing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .behaviour import PaymentModel
from .calendar import N_WEEKS
from .cash import roll_forward
from .forecast import ForecastResult, Scenario, credit_line, run_forecast
from .io import Inputs


def top_customer(inputs: Inputs) -> str:
    """Customer with the largest open AR balance."""
    return str(inputs.ar_open.groupby("customer_id")["amount"].sum().idxmax())


def standard_scenarios(inputs: Inputs, ap_policy: str = "due") -> list[Scenario]:
    top = top_customer(inputs)
    return [
        Scenario("Base", ap_policy=ap_policy),
        Scenario("Downside", customer_delay_days={top: 21}, pipeline_scale=0.8, ap_policy=ap_policy),
        Scenario("Upside", all_delay_days=-5, pipeline_scale=1.1, ap_policy=ap_policy),
    ]


def run_scenarios(inputs: Inputs, model: PaymentModel, scenarios: list[Scenario]) -> dict[str, ForecastResult]:
    return {s.name: run_forecast(inputs, model, s) for s in scenarios}


@dataclass
class MonteCarloResult:
    n_sims: int
    closing: np.ndarray  # (S, W)
    net_position: np.ndarray  # closing cash - credit balance, (S, W)
    drawn: np.ndarray  # (S, W)
    breach_prob: np.ndarray  # P(closing < min cash) per week (credit exhausted)
    draw_prob: np.ndarray  # P(any draw in week)

    def bands(self, which: str = "net_position") -> pd.DataFrame:
        a = getattr(self, which)
        p10, p50, p90 = np.percentile(a, [10, 50, 90], axis=0)
        return pd.DataFrame({"P10": p10, "P50": p50, "P90": p90})


def monte_carlo(inputs: Inputs, model: PaymentModel, sc: Scenario | None = None, n_sims: int = 2000,
                seed: int = 7, n_weeks: int = N_WEEKS) -> MonteCarloResult:
    """Simulate collection timing (and pipeline win/loss) with fixed disbursements.

    Each open invoice's days-late is resampled from its customer's empirical
    history (conditional on still being unpaid). Each pipeline deal is won
    with its probability and collected after terms + a sampled delay.
    """
    sc = sc or Scenario()
    rng = np.random.default_rng(seed)
    base = run_forecast(inputs, model, sc, n_weeks)
    as_of = inputs.bank.as_of
    receipts = np.zeros((n_sims, n_weeks + 1))
    rows = np.arange(n_sims)

    for inv in inputs.ar_open.itertuples(index=False):
        due = pd.Timestamp(inv.due_date)
        elapsed = (as_of - due).days
        lates = model.sample_lates(inv.customer_id, elapsed, n_sims, rng) + sc.delay_for(inv.customer_id)
        days_from_asof = np.maximum(lates - elapsed, 0)  # paid_date - as_of, never before as_of
        w = np.clip(days_from_asof // 7, 0, n_weeks).astype(int)
        np.add.at(receipts, (rows, w), float(inv.amount))

    pipe = base.pipeline
    for deal in pipe.itertuples(index=False):
        win = rng.random(n_sims) < deal.win_prob
        lates = model.sample_lates(deal.customer_id, -10**6, n_sims, rng) + sc.delay_for(deal.customer_id)
        inv_off = (pd.Timestamp(deal.expected_invoice_date) - as_of).days + int(deal.terms_days)
        days_from_asof = np.maximum(inv_off + lates, 0)
        w = np.clip(days_from_asof // 7, 0, n_weeks).astype(int)
        np.add.at(receipts, (rows, w), np.where(win, float(deal.amount) * sc.pipeline_scale, 0.0))

    r = receipts[:, :n_weeks]
    d = np.tile(base.total_disbursements, (n_sims, 1))
    rf = roll_forward(inputs.bank.balance, r, d, credit_line(inputs))
    return MonteCarloResult(
        n_sims=n_sims,
        closing=rf["closing"],
        net_position=rf["closing"] - rf["drawn_close"],
        drawn=rf["drawn_close"],
        breach_prob=(rf["closing"] < inputs.bank.min_cash - 1e-6).mean(axis=0),
        draw_prob=(rf["draw"] > 0).mean(axis=0),
    )
