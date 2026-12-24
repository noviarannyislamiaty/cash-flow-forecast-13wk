# 13-Week Cash Flow Forecast for a Small Manufacturer

A rolling 13-week **direct** cash flow forecast in Python, built for a fictional client.
It learns how each customer actually pays and forecasts collections from that. It also schedules supplier
payments, manages a revolving credit line, runs scenarios and simulates collection timing (P10/P50/P90).
Results go to a formatted Excel workbook, PNG charts, a CLI and a FastAPI endpoint.

> **Portfolio demo.** The client "Saltmeadow Joinery Co." and all of its customers and vendors are fictional.
> All data is synthetic and was produced by a seeded script (`cashflow/data_gen.py`). Nothing here is financial advice.

## Client problem

Saltmeadow Joinery Co. is a fictional 25-person joinery workshop. It is profitable on paper but keeps
running short of cash. Payroll goes out every two weeks. Large customers pay weeks after their due date.
Timber suppliers offer early-payment discounts that the owner can never afford to take. The owner's
spreadsheet assumes every customer pays on the due date, so the cash gaps always arrive as a surprise.

They asked for:
1. a weekly cash view for the next 13 weeks, rebuilt every Monday from the ledgers,
2. collection dates based on how each customer really pays,
3. warnings before cash drops below the bank's minimum, and the credit-line draws needed to cover it,
4. "what if" answers, for example "what if our biggest customer pays 3 weeks late and sales drop 20%?",
5. an Excel file the bookkeeper can read, plus an API for their dashboard.

## Solution

| Component | What it does | Module |
|---|---|---|
| Ingestion & validation | Loads 8 CSVs: open AR, paid AR history, open AP, payroll calendar, recurring costs, pipeline, bank/credit line, customers. Checks schema, dates, negative amounts, duplicate IDs, unknown customers and probability ranges. | `io.py` |
| Payment-behaviour model | Builds a per-customer empirical distribution of *days late* (paid − due) from paid invoices. Customers with little history are shrunk towards the portfolio median. Invoices that are already overdue are predicted **conditional on still being unpaid**. | `behaviour.py` |
| Backtest | Rolling-origin backtest at 8 monthly origins. It trains only on invoices paid before each origin and compares the model with the naive "pays on due date" rule (MAE in days, plus mean absolute weekly cash error). | `behaviour.py` |
| AP scheduling | `due`: pay on the due date. `discount_cash_only`: take an early-payment discount only if unfinanced cash stays above the minimum. `discount_with_credit`: may use credit headroom, but only when the discount's annualised rate beats the credit-line rate. | `ap.py` |
| Cash roll-forward | Opening → receipts → disbursements → weekly interest on the drawn balance → automatic draw up to the minimum cash level → repayment above minimum + buffer → closing. Vectorised so the same code runs one path or thousands. | `cash.py` |
| Forecast table | Receipts by category (AR collections, pipeline) and disbursements by category (AP, payroll, payroll taxes, rent, loans, subscriptions, insurance, fuel, materials, interest). Alert flags per week: `BELOW_MIN_CASH`, `OVERDRAWN`, `CREDIT_DRAW`, `CREDIT_REPAY`, `CREDIT_MAXED`. | `forecast.py` |
| Scenarios + Monte Carlo | Base / Downside / Upside scenarios. Monte Carlo resamples each invoice's lateness from its customer's history and draws each pipeline deal win/loss, giving P10/P50/P90 bands. | `scenarios.py` |
| Outputs | Excel workbook (openpyxl), where totals, net flow, closing cash and the next week's opening are **live formulas**. PNG charts, CSVs, a JSON summary, a CLI and FastAPI. | `excel.py`, `charts.py`, `cli.py`, `api.py` |

## Architecture

```
 data/*.csv ──► io.load_inputs (validate) ──► Inputs
                                              │
       ar_paid_history ──► PaymentModel.fit ──┼──► backtest (model vs naive due date)
                                              ▼
   open AR ─► predicted pay date ─┐     pipeline ─► E[amount] × prob, terms + late
                                  ▼          │
             weekly buckets (calendar.bucket) ◄┘
                                  │
   payroll + recurring ─► operating disbursements ─► ap.schedule (due / discount rules)
                                  │
                                  ▼
               cash.roll_forward (interest, draw, repay, alerts)
                     │                         │
          forecast.run_forecast         scenarios.monte_carlo (S × 13 paths)
                     │                         │
                     └────────────┬────────────┘
                                  ▼
       excel.write_workbook · charts.*.png · summary.json · CLI · FastAPI /forecast
```

## How to run

Requires Python 3.11+ (developed on 3.13).

```bash
python3 -m pip install -r requirements.txt

# (optional) regenerate the synthetic data - deterministic, identical to the committed data/
python3 scripts/generate_data.py

# full run: backtest, 3 scenarios, 2,000 Monte Carlo paths, Excel + charts -> outputs/
python3 -m cashflow.cli run --data data --out outputs --sims 2000 --seed 7

# compare the AP discount policy
python3 -m cashflow.cli run --data data --out outputs_disc --ap-policy discount_with_credit

# backtest only
python3 -m cashflow.cli backtest --data data

# ad-hoc what-if: customer C05 pays 21 days later, pipeline -20%
python3 -m cashflow.cli scenario --data data --delay C05=21 --pipeline-scale 0.8

# API (needs uvicorn: python3 -m pip install uvicorn)
python3 -m uvicorn cashflow.api:app
# POST /forecast {"customer_delay_days": {"C05": 21}, "pipeline_scale": 0.8, "monte_carlo_sims": 1000}

# tests (from the project root)
python3 -m pytest -q
```

## Measured demo results

All figures below come from running `python3 -m cashflow.cli run --data data --out outputs --sims 2000 --seed 7`
on the committed synthetic data (as-of Monday 2026-12-28; 44 open invoices worth 370,547; opening cash 38,500;
minimum cash 25,000; credit line 60,000 with 10,000 already drawn at 10.5%). They show what the code does on
synthetic data. They do not predict any real business.

**Backtest, behaviour model vs "customer pays on due date"** (8 origins, Mar–Sep 2026, 29–42 open invoices each):

| Metric (mean over origins) | Naive due date | Behaviour model | Change |
|---|---|---|---|
| MAE of collection date (days) | 12.78 | 6.69 | −47.6% |
| Mean absolute weekly receipts error | 18,846 | 11,110 | −41.0% |

The model's day-level error was lower at all 8 origins. On the weekly cash error it was lower at 7 of 8
(the 2026-08-03 origin was worse: 14,137 vs 11,994). See `outputs/backtest.csv`.

**13-week deterministic scenarios (AP policy = pay on due date):**

| Scenario | Lowest closing cash | Ending cash | Ending credit balance | Peak credit balance | Weeks with a draw | Interest |
|---|---|---|---|---|---|---|
| Base | 25,000 (W1) | 36,231 | 0 | 43,718 | 2 | 235 |
| Downside (top customer C05 pays +21 days, pipeline −20%) | 25,000 | 25,000 | 24,998 | 43,718 | 6 | 424 |
| Upside (all collections 5 days earlier, pipeline +10%) | 25,000 | 44,274 | 0 | 4,543 | 1 | 29 |

In every scenario the credit line has to cover a gap in week 1 (payroll, rent and 44k of supplier bills fall due
in the same week). In the downside, the business ends the quarter with about 25k still drawn, so its net cash
position falls from 36,231 to about 0.

**AP discount policy** (`--ap-policy discount_with_credit`): 3 discounts taken, saving 315.06 and adding
96.32 of extra interest. Ending cash is 36,450 vs 36,231. The peak credit balance rises to 59,586, close to the
60,000 limit, so this policy trades liquidity headroom for a small saving.

**Monte Carlo (2,000 paths, seed 7, base scenario):**
- Week-13 net cash position (cash − credit balance): **P10 −1,215 / P50 26,501 / P90 53,986**.
  The P50 is below the deterministic 36,231 because the deterministic forecast books pipeline at expected value
  and uses median timing. In the simulation, deals are all-or-nothing and some collections slip past week 13.
- P(credit draw in week 1) = 96.9%. P90 of the peak credit balance = 52,218.
- Highest weekly probability that cash falls below the minimum after the line is maxed = 1.65%.

Output files in `outputs/`:
- `cash_flow_forecast_13wk.xlsx` (sheets: 13-Week Forecast, Scenarios, one forecast sheet per scenario, Monte Carlo, AR Collections, AP Schedule, Backtest)
- `cash_runway_fan_chart.png`: P10–P90 band of net cash position, P50, deterministic base and downside
- `receipts_vs_disbursements.png`: weekly receipts vs disbursements, closing cash and credit balance
- `backtest_mae.png`: collection-date MAE by origin, model vs naive
- `forecast_base.csv`, `backtest.csv`, `summary.json`

## What is tested / not tested

`python3 -m pytest -q`: 110 tests, all passing.

**Tested**
- Hand-calculated cash roll-forwards: draws capped at the limit, full and partial repayment, the repay buffer,
  weekly interest (52,000 at 10% = 100/week), interest starting the week after a draw, and accounting
  identities (opening + receipts − disbursements − interest + draw − repay = closing, and next opening = closing).
- A tiny hand-built dataset forecast checked week by week (receipt weeks, rent dates, closing cash for every week).
- Week bucketing edge cases (overdue → week 1, day 6/7 boundary, beyond horizon dropped).
- Payment model: the shrinkage formula, conditional prediction for overdue invoices, the fallback when history
  has nothing that late, sampler bounds and reproducibility. Backtest has no train/test leakage and gives
  exactly 0 error on constant-lateness data.
- AP rules: discount APR (2/10 net 30 = 37.2%), discount taken or refused depending on cash, credit-rate guard,
  expired discounts.
- Scenarios are ordered (downside < base < upside). The Monte Carlo is reproducible with a seed, matches the
  deterministic forecast when there is no uncertainty, and has the right mean for a 50% pipeline deal.
- Excel: totals and closing cash are formulas, opening links to the previous week's closing, line items
  reconcile to the engine, and the scenario and Monte Carlo sheets hold the right values. PNGs are valid files.
- CLI commands, FastAPI endpoints (roll-forward consistency, validation errors 422), input validation errors,
  and the committed data matching the seeded generator byte for byte.

**Not tested / limitations**
- Real-world accuracy. The only accuracy evidence is a backtest on **synthetic** data where customer behaviour
  is stationary by construction. Real payment behaviour drifts (disputes, seasonality, a customer in trouble).
- The model is trained only on invoices already paid, so very late payers are under-represented (right-censoring).
  Backtest origins stop 13 weeks before the as-of date. Invoices from those periods that are still unpaid today
  are missing from the history.
- No new sales beyond the pipeline, no VAT/sales-tax remittances, no FX, no partial payments or credit notes.
- The AP discount rule ignores credit-line interest inside its cash check, and processes discounts greedily
  (earliest deadline first, not an optimiser).
- Excel formulas were checked structurally and by recomputing them in Python. The workbook was not opened
  in Excel or LibreOffice during the tests.
- The API is a demo. It has no authentication, rate limiting or persistence, and it is not deployed anywhere.
- Not financial advice.

## Project layout

```
cashflow/        package (io, calendar, behaviour, ap, cash, forecast, scenarios, excel, charts, pipeline, cli, api, data_gen)
data/            seeded synthetic CSVs
outputs/         demo outputs produced by the CLI run above
scripts/         generate_data.py
tests/           pytest suite (110 tests)
```
