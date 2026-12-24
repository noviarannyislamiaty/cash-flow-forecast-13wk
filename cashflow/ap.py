"""Accounts-payable payment scheduling rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import N_WEEKS, week_index

POLICIES = ("due", "discount_cash_only", "discount_with_credit")


def discount_apr(discount_pct: float, discount_days: int, terms_days: int) -> float:
    """Annualised cost of NOT taking an early-payment discount (simple interest)."""
    if discount_pct <= 0 or terms_days <= discount_days:
        return 0.0
    return discount_pct / (1 - discount_pct) * 365.0 / (terms_days - discount_days)


def schedule_due(ap: pd.DataFrame, as_of) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    out = ap.copy()
    due = pd.to_datetime(out["due_date"])
    out["pay_date"] = due.where(due >= as_of, as_of)
    out["pay_amount"] = out["amount"].astype(float)
    out["discount_taken"] = False
    out["discount_saving"] = 0.0
    return out


def schedule(
    ap: pd.DataFrame,
    as_of,
    policy: str,
    opening: float,
    other_receipts: np.ndarray,
    other_disbursements: np.ndarray,
    min_cash: float,
    credit_headroom: float = 0.0,
    credit_rate: float = 0.0,
    n_weeks: int = N_WEEKS,
) -> pd.DataFrame:
    """Schedule AP payments.

    - ``due``: pay every bill on its due date (overdue bills in week 1).
    - ``discount_cash_only``: pay early at the discount deadline when the
      unfinanced cash path stays >= min_cash in every week between the early
      payment and the original due week.
    - ``discount_with_credit``: as above but the credit headroom may be used,
      only for discounts whose annualised rate beats the credit-line rate.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown AP policy {policy!r}; choose from {POLICIES}")
    as_of = pd.Timestamp(as_of)
    out = schedule_due(ap, as_of)
    if policy == "due":
        return out

    def disb_vector(df):
        v = np.zeros(n_weeks + 1)
        np.add.at(v, week_index(df["pay_date"], as_of, n_weeks), df["pay_amount"].to_numpy(float))
        return v[:n_weeks]

    floor = min_cash - (credit_headroom if policy == "discount_with_credit" else 0.0)
    bill_dates = pd.to_datetime(out["bill_date"])
    deadline = bill_dates + pd.to_timedelta(out["discount_days"].astype(int), unit="D")
    terms = (pd.to_datetime(out["due_date"]) - bill_dates).dt.days
    cand = out.index[(out["discount_pct"] > 0) & (deadline >= as_of) & (deadline < pd.to_datetime(out["due_date"]))]
    # earliest deadline first
    for i in sorted(cand, key=lambda j: deadline[j]):
        apr = discount_apr(float(out.at[i, "discount_pct"]), int(out.at[i, "discount_days"]), int(terms[i]))
        if policy == "discount_with_credit" and apr <= credit_rate:
            continue
        trial = out.copy()
        trial.at[i, "pay_date"] = deadline[i]
        trial.at[i, "pay_amount"] = round(float(out.at[i, "amount"]) * (1 - float(out.at[i, "discount_pct"])), 2)
        unfinanced = opening + np.cumsum(other_receipts - other_disbursements - disb_vector(trial))
        w_early = int(week_index([deadline[i]], as_of, n_weeks)[0])
        w_due = int(week_index([out.at[i, "pay_date"]], as_of, n_weeks)[0])
        window = unfinanced[w_early:min(w_due, n_weeks)]
        if w_early >= n_weeks:
            continue
        if len(window) == 0 or window.min() >= floor - 1e-9:
            trial.at[i, "discount_taken"] = True
            trial.at[i, "discount_saving"] = float(out.at[i, "amount"]) - float(trial.at[i, "pay_amount"])
            out = trial
    return out
