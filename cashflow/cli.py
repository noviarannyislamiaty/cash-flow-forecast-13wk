"""Command-line interface.

Examples (from the project root):
    python3 -m cashflow.cli run --data data --out outputs
    python3 -m cashflow.cli backtest --data data
    python3 -m cashflow.cli scenario --data data --delay C05=21 --pipeline-scale 0.8
    python3 -m cashflow.cli generate-data --out data
"""
from __future__ import annotations

import argparse
import json
import sys

from .ap import POLICIES


def _parse_delays(items: list[str]) -> dict[str, int]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise argparse.ArgumentTypeError(f"--delay expects CUSTOMER=DAYS, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = int(v)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cashflow", description="13-week direct cash flow forecast")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full run: backtest, scenarios, Monte Carlo, Excel + charts")
    r.add_argument("--data", default="data")
    r.add_argument("--out", default="outputs")
    r.add_argument("--sims", type=int, default=2000)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--ap-policy", choices=POLICIES, default="due")
    r.add_argument("--no-charts", action="store_true")
    b = sub.add_parser("backtest", help="behaviour model vs naive due-date backtest")
    b.add_argument("--data", default="data")
    s = sub.add_parser("scenario", help="run one custom scenario and print the weekly table")
    s.add_argument("--data", default="data")
    s.add_argument("--name", default="Custom")
    s.add_argument("--delay", action="append", default=[], help="CUSTOMER=DAYS extra lateness (repeatable)")
    s.add_argument("--all-delay", type=int, default=0)
    s.add_argument("--pipeline-scale", type=float, default=1.0)
    s.add_argument("--ap-policy", choices=POLICIES, default="due")
    g = sub.add_parser("generate-data", help="regenerate synthetic sample CSVs")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=20261223)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        from .pipeline import run_all
        summ = run_all(args.data, args.out, n_sims=args.sims, seed=args.seed, ap_policy=args.ap_policy,
                       make_charts=not args.no_charts)
        print(json.dumps(summ, indent=2, default=str))
    elif args.cmd == "backtest":
        from .behaviour import backtest, default_origins
        from .io import load_inputs
        inp = load_inputs(args.data)
        res = backtest(inp.ar_paid_history, default_origins(inp.bank.as_of))
        print(res.per_origin.round(2).to_string(index=False))
        print(json.dumps(res.summary, indent=2))
    elif args.cmd == "scenario":
        from .behaviour import PaymentModel
        from .forecast import Scenario, run_forecast
        from .io import load_inputs
        inp = load_inputs(args.data)
        m = PaymentModel().fit(inp.ar_paid_history)
        sc = Scenario(args.name, customer_delay_days=_parse_delays(args.delay), all_delay_days=args.all_delay,
                      pipeline_scale=args.pipeline_scale, ap_policy=args.ap_policy)
        fr = run_forecast(inp, m, sc)
        print(fr.table().round(0).to_string())
        print(json.dumps(fr.summary(), indent=2))
    elif args.cmd == "generate-data":
        from .data_gen import generate
        for k, v in generate(args.out, seed=args.seed).items():
            print(f"{k:16s} {len(v):5d} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
