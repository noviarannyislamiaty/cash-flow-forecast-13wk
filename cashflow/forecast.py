"""Deterministic 13-week direct cash flow forecast."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ap as ap_rules
from .behaviour import PaymentModel
from .calendar import N_WEEKS, bucket, week_labels, week_starts
from .cash import CreditLine, alerts, roll_forward
from .io import Inputs

RECEIPT_CATS = ["AR collections", "Pipeline sales"]
DISB_ORDER = ["AP vendors", "Payroll", "Payroll taxes", "Rent", "Loan repayments", "Subscriptions",
              "Insurance", "Vehicle & fuel", "Materials", "Other"]


@dataclass
class Scenario:
    name: str = "Base"
    customer_delay_days: dict[str, int] = field(default_factory=dict)  # extra days late for named customers
    all_delay_days: int = 0  # shift for all collections (negative = earlier)
    pipeline_scale: float = 1.0  # multiplies deal amounts
    pipeline_prob_scale: float = 1.0  # multiplies win probabilities (capped at 1)
    disbursement_scale: float = 1.0  # multiplies non-AP operating disbursements
    ap_policy: str = "due"

    def delay_for(self, customer_id: str) -> int:
        return int(self.all_delay_days + self.customer_delay_days.get(customer_id, 0))


def expand_recurring(rec: pd.DataFrame, as_of, n_weeks: int = N_WEEKS) -> pd.DataFrame:
    """Expand recurring expense definitions into dated payments inside the horizon."""
    as_of = pd.Timestamp(as_of).normalize()
    end = as_of + pd.Timedelta(days=7 * n_weeks - 1)
    rows = []
    for r in rec.itertuples(index=False):
        start = pd.Timestamp(r.start_date)
        stop = pd.Timestamp(r.end_date) if pd.notna(r.end_date) else end
        if r.frequency == "weekly":
            dates = [d + pd.Timedelta(days=int(r.day)) for d in week_starts(as_of, n_weeks)]
        elif r.frequency in ("monthly", "quarterly"):
            months = pd.date_range(as_of.replace(day=1), end, freq="MS")
            dates = []
            for m in months:
                if r.frequency == "quarterly" and ((m.year - start.year) * 12 + m.month - start.month) % 3 != 0:
                    continue
                day = min(int(r.day), m.days_in_month)
                dates.append(m.replace(day=day))
        else:
            raise ValueError(f"unknown frequency {r.frequency!r}")
        for d in dates:
            if as_of <= d <= end and start <= d <= stop:
                rows.append((d, r.category, float(r.amount), r.name))
    return pd.DataFrame(rows, columns=["date", "category", "amount", "name"])


def pipeline_expected(inputs: Inputs, model: PaymentModel, sc: Scenario) -> pd.DataFrame:
    p = inputs.pipeline.merge(inputs.customers[["customer_id", "terms_days"]], on="customer_id", how="left")
    p = p.copy()
    p["win_prob"] = np.minimum(p["probability"] * sc.pipeline_prob_scale, 1.0)
    p["exp_amount"] = p["amount"] * sc.pipeline_scale * p["win_prob"]
    lates = np.array([model.expected_late(c) + sc.delay_for(c) for c in p["customer_id"]])
    p["exp_receipt_date"] = (
        pd.to_datetime(p["expected_invoice_date"])
        + pd.to_timedelta(p["terms_days"].astype(int), unit="D")
        + pd.to_timedelta(np.round(lates).astype(int), unit="D")
    )
    return p


def ar_predictions(inputs: Inputs, model: PaymentModel, sc: Scenario) -> pd.DataFrame:
    as_of = inputs.bank.as_of
    pred = model.predict(inputs.ar_open, as_of)
    shift = pd.to_timedelta([sc.delay_for(c) for c in pred["customer_id"]], unit="D")
    d = pd.to_datetime(pred["pred_paid_date"]) + shift
    pred["scenario_paid_date"] = d.where(d >= as_of, as_of)
    return pred


@dataclass
class ForecastResult:
    scenario: Scenario
    as_of: pd.Timestamp
    labels: list[str]
    receipts: dict[str, np.ndarray]
    disbursements: dict[str, np.ndarray]
    rf: dict[str, np.ndarray]
    flags: list[str]
    ap_schedule: pd.DataFrame
    ar_pred: pd.DataFrame
    pipeline: pd.DataFrame
    min_cash: float

    @property
    def total_receipts(self) -> np.ndarray:
        return sum(self.receipts.values())

    @property
    def total_disbursements(self) -> np.ndarray:
        return sum(self.disbursements.values())

    def table(self) -> pd.DataFrame:
        rows = {"Opening cash": self.rf["opening"]}
        for k, v in self.receipts.items():
            rows[f"Receipts: {k}"] = v
        rows["Total receipts"] = self.total_receipts
        for k, v in self.disbursements.items():
            rows[f"Disbursements: {k}"] = v
        rows["Disbursements: Credit line interest"] = self.rf["interest"]
        rows["Total disbursements"] = self.total_disbursements + self.rf["interest"]
        rows["Net cash flow (pre-financing)"] = rows["Total receipts"] - rows["Total disbursements"]
        rows["Credit line draw"] = self.rf["draw"]
        rows["Credit line repayment"] = -self.rf["repay"]
        rows["Closing cash"] = self.rf["closing"]
        rows["Credit line balance"] = self.rf["drawn_close"]
        rows["Minimum cash threshold"] = np.full(len(self.labels), self.min_cash)
        df = pd.DataFrame(rows, index=self.labels).T
        return df

    def summary(self) -> dict:
        c = self.rf["closing"]
        return {
            "scenario": self.scenario.name,
            "ending_cash": float(c[-1]),
            "lowest_closing_cash": float(c.min()),
            "lowest_week": self.labels[int(c.argmin())],
            "peak_credit_balance": float(self.rf["drawn_close"].max()),
            "weeks_with_draw": int((self.rf["draw"] > 0).sum()),
            "weeks_below_min": int((c < self.min_cash - 1e-6).sum()),
            "total_receipts": float(self.total_receipts.sum()),
            "total_disbursements": float((self.total_disbursements + self.rf["interest"]).sum()),
            "discounts_taken": int(self.ap_schedule["discount_taken"].sum()),
            "discount_savings": float(self.ap_schedule["discount_saving"].sum()),
            "interest_paid": float(self.rf["interest"].sum()),
        }


def credit_line(inputs: Inputs) -> CreditLine:
    b = inputs.bank
    return CreditLine(b.credit_limit, b.credit_drawn, b.credit_rate, b.min_cash, b.repay_buffer)


def operating_disbursements(inputs: Inputs, sc: Scenario, n_weeks: int = N_WEEKS) -> dict[str, np.ndarray]:
    as_of = inputs.bank.as_of
    out: dict[str, np.ndarray] = {}
    for cat, g in inputs.payroll.groupby("category"):
        out[cat] = bucket(g["pay_date"], g["amount"], as_of, n_weeks) * sc.disbursement_scale
    rec = expand_recurring(inputs.recurring, as_of, n_weeks)
    for cat, g in rec.groupby("category"):
        out[cat] = out.get(cat, np.zeros(n_weeks)) + bucket(g["date"], g["amount"], as_of, n_weeks) * sc.disbursement_scale
    return out


def run_forecast(inputs: Inputs, model: PaymentModel, sc: Scenario | None = None, n_weeks: int = N_WEEKS) -> ForecastResult:
    sc = sc or Scenario()
    as_of = inputs.bank.as_of
    ar = ar_predictions(inputs, model, sc)
    pipe = pipeline_expected(inputs, model, sc)
    receipts = {
        "AR collections": bucket(ar["scenario_paid_date"], ar["amount"], as_of, n_weeks),
        "Pipeline sales": bucket(pipe["exp_receipt_date"], pipe["exp_amount"], as_of, n_weeks),
    }
    op = operating_disbursements(inputs, sc, n_weeks)
    other_d = sum(op.values()) if op else np.zeros(n_weeks)
    line = credit_line(inputs)
    aps = ap_rules.schedule(
        inputs.ap_open, as_of, sc.ap_policy, inputs.bank.balance, sum(receipts.values()), other_d,
        inputs.bank.min_cash, credit_headroom=line.limit - line.drawn, credit_rate=line.rate, n_weeks=n_weeks,
    )
    disb = {"AP vendors": bucket(aps["pay_date"], aps["pay_amount"], as_of, n_weeks)}
    for cat in DISB_ORDER:
        if cat in op:
            disb[cat] = op[cat]
    for cat in op:
        if cat not in disb:
            disb[cat] = op[cat]
    rf = roll_forward(inputs.bank.balance, sum(receipts.values()), sum(disb.values()), line)
    return ForecastResult(sc, as_of, week_labels(as_of, n_weeks), receipts, disb, rf,
                          alerts(rf, inputs.bank.min_cash), aps, ar, pipe, inputs.bank.min_cash)
