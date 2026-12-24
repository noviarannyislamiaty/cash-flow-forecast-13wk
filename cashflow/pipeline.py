"""End-to-end run: load -> fit -> backtest -> scenarios -> Monte Carlo -> outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import charts
from .behaviour import PaymentModel, backtest, default_origins
from .excel import write_workbook
from .io import load_inputs
from .scenarios import monte_carlo, run_scenarios, standard_scenarios


def run_all(data_dir: str | Path, out_dir: str | Path, n_sims: int = 2000, seed: int = 7,
            ap_policy: str = "due", make_charts: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(data_dir)
    model = PaymentModel().fit(inputs.ar_paid_history)
    bt = backtest(inputs.ar_paid_history, default_origins(inputs.bank.as_of))
    scen = standard_scenarios(inputs, ap_policy=ap_policy)
    results = run_scenarios(inputs, model, scen)
    mc = monte_carlo(inputs, model, scen[0], n_sims=n_sims, seed=seed)
    base = results["Base"]
    base.table().round(2).to_csv(out / "forecast_base.csv")
    bt.per_origin.round(3).to_csv(out / "backtest.csv", index=False)
    write_workbook(out / "cash_flow_forecast_13wk.xlsx", results, mc, bt.per_origin, bt.summary)
    files = ["forecast_base.csv", "backtest.csv", "cash_flow_forecast_13wk.xlsx"]
    if make_charts:
        charts.fan_chart(out / "cash_runway_fan_chart.png", base, mc, results)
        charts.receipts_vs_disbursements(out / "receipts_vs_disbursements.png", base)
        charts.backtest_chart(out / "backtest_mae.png", bt.per_origin)
        files += ["cash_runway_fan_chart.png", "receipts_vs_disbursements.png", "backtest_mae.png"]
    net = mc.bands("net_position")
    summary = {
        "as_of": str(inputs.bank.as_of.date()),
        "backtest": bt.summary,
        "scenarios": {k: v.summary() for k, v in results.items()},
        "monte_carlo": {
            "n_sims": n_sims,
            "seed": seed,
            "week13_net_position": {k: float(net[k].iloc[-1]) for k in ("P10", "P50", "P90")},
            "week13_closing_cash": {k: float(v) for k, v in mc.bands("closing").iloc[-1].items()},
            "max_weekly_prob_below_min_cash": float(mc.breach_prob.max()),
            "prob_credit_draw_week1": float(mc.draw_prob[0]),
            "p90_peak_credit_balance": float(np.percentile(mc.drawn.max(axis=1), 90)),
        },
        "files": files,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
