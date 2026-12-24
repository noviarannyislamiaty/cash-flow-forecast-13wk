"""Loading and validation of the input CSVs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED = {
    "customers": ["customer_id", "name", "terms_days"],
    "ar_paid_history": ["invoice_id", "customer_id", "invoice_date", "due_date", "amount", "paid_date"],
    "ar_open": ["invoice_id", "customer_id", "invoice_date", "due_date", "amount"],
    "ap_open": ["bill_id", "vendor", "category", "bill_date", "due_date", "amount", "discount_pct", "discount_days"],
    "payroll": ["pay_date", "category", "amount"],
    "recurring": ["name", "category", "amount", "frequency", "day", "start_date", "end_date"],
    "pipeline": ["deal_id", "customer_id", "amount", "probability", "expected_invoice_date"],
    "bank": ["as_of_date", "balance", "min_cash", "credit_line_limit", "credit_line_drawn", "credit_line_rate", "repay_buffer"],
}
DATE_COLS = {
    "ar_paid_history": ["invoice_date", "due_date", "paid_date"],
    "ar_open": ["invoice_date", "due_date"],
    "ap_open": ["bill_date", "due_date"],
    "payroll": ["pay_date"],
    "recurring": ["start_date", "end_date"],
    "pipeline": ["expected_invoice_date"],
    "bank": ["as_of_date"],
}


class DataValidationError(ValueError):
    pass


@dataclass
class Bank:
    as_of: pd.Timestamp
    balance: float
    min_cash: float
    credit_limit: float
    credit_drawn: float
    credit_rate: float
    repay_buffer: float


@dataclass
class Inputs:
    customers: pd.DataFrame
    ar_paid_history: pd.DataFrame
    ar_open: pd.DataFrame
    ap_open: pd.DataFrame
    payroll: pd.DataFrame
    recurring: pd.DataFrame
    pipeline: pd.DataFrame
    bank: Bank


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED[name] if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing columns {missing}")
    df = df.copy()
    for c in DATE_COLS.get(name, []):
        df[c] = pd.to_datetime(df[c], errors="coerce", format="ISO8601")
        if c != "end_date" and df[c].isna().any():
            raise DataValidationError(f"{name}: unparseable/missing dates in {c}")
    if "amount" in df.columns:
        if df["amount"].isna().any() or (df["amount"] < 0).any():
            raise DataValidationError(f"{name}: amounts must be non-negative numbers")
    if name == "pipeline" and not df["probability"].between(0, 1).all():
        raise DataValidationError("pipeline: probability must be within [0, 1]")
    if name == "ap_open" and not df["discount_pct"].between(0, 0.2).all():
        raise DataValidationError("ap_open: discount_pct must be within [0, 0.2]")
    if name in ("ar_open", "ar_paid_history") and (df["due_date"] < df["invoice_date"]).any():
        raise DataValidationError(f"{name}: due_date before invoice_date")
    if name in ("ar_open", "ap_open", "ar_paid_history", "pipeline"):
        key = REQUIRED[name][0]
        if df[key].duplicated().any():
            raise DataValidationError(f"{name}: duplicate {key}")
    return df


def load_inputs(data_dir: str | Path) -> Inputs:
    d = Path(data_dir)
    frames = {}
    for name in REQUIRED:
        path = d / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames[name] = validate(name, pd.read_csv(path))
    b = frames.pop("bank").iloc[0]
    bank = Bank(
        as_of=pd.Timestamp(b["as_of_date"]),
        balance=float(b["balance"]),
        min_cash=float(b["min_cash"]),
        credit_limit=float(b["credit_line_limit"]),
        credit_drawn=float(b["credit_line_drawn"]),
        credit_rate=float(b["credit_line_rate"]),
        repay_buffer=float(b["repay_buffer"]),
    )
    known = set(frames["customers"]["customer_id"])
    for nm in ("ar_open", "ar_paid_history", "pipeline"):
        unknown = set(frames[nm]["customer_id"]) - known
        if unknown:
            raise DataValidationError(f"{nm}: unknown customers {sorted(unknown)}")
    return Inputs(bank=bank, **frames)
