"""Customer payment-behaviour model and backtest against the naive due-date rule.

The model learns, per customer, the empirical distribution of ``days_late``
(paid_date - due_date) from the paid-invoice history. A customer with few paid
invoices is shrunk towards the portfolio-wide distribution.

For an invoice that is already overdue at the forecast date, the prediction is
conditional on "not paid yet": only historical lateness values larger than the
elapsed lateness are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calendar import N_WEEKS, bucket


@dataclass
class PaymentModel:
    min_history: int = 5
    shrink_k: float = 5.0
    overdue_fallback_days: int = 7
    customer_lates: dict[str, np.ndarray] = field(default_factory=dict)
    global_lates: np.ndarray = field(default_factory=lambda: np.array([0.0]))

    def fit(self, paid: pd.DataFrame) -> "PaymentModel":
        if len(paid) == 0:
            raise ValueError("PaymentModel.fit needs at least one paid invoice")
        late = (pd.to_datetime(paid["paid_date"]) - pd.to_datetime(paid["due_date"])).dt.days
        self.global_lates = np.sort(late.to_numpy(dtype=float))
        self.customer_lates = {
            cid: np.sort(v.to_numpy(dtype=float)) for cid, v in late.groupby(paid["customer_id"])
        }
        return self

    # --- point estimates -------------------------------------------------
    def expected_late(self, customer_id: str) -> float:
        """Shrunk median days late for a customer."""
        g = float(np.median(self.global_lates))
        c = self.customer_lates.get(customer_id)
        if c is None or len(c) == 0:
            return g
        n = len(c)
        return (n * float(np.median(c)) + self.shrink_k * g) / (n + self.shrink_k)

    def _pool(self, customer_id: str) -> np.ndarray:
        c = self.customer_lates.get(customer_id)
        if c is None or len(c) < self.min_history:
            return self.global_lates
        return c

    def predict_paid_date(self, customer_id: str, due_date, as_of) -> pd.Timestamp:
        due = pd.Timestamp(due_date)
        as_of = pd.Timestamp(as_of)
        elapsed = (as_of - due).days  # days already late (negative = not yet due)
        est = self.expected_late(customer_id)
        if est > elapsed:
            return due + pd.Timedelta(days=int(round(est)))
        # already past the typical payment date: condition on survival
        pool = self._pool(customer_id)
        tail = pool[pool > elapsed]
        if len(tail) == 0:
            return as_of + pd.Timedelta(days=self.overdue_fallback_days)
        return due + pd.Timedelta(days=int(round(float(np.median(tail)))))

    def predict(self, open_ar: pd.DataFrame, as_of) -> pd.DataFrame:
        out = open_ar.copy()
        out["pred_paid_date"] = [
            self.predict_paid_date(c, d, as_of) for c, d in zip(out["customer_id"], out["due_date"])
        ]
        out["naive_paid_date"] = naive_paid_dates(out["due_date"], as_of).to_numpy()
        return out

    # --- sampling (Monte Carlo) ----------------------------------------
    def sample_lates(self, customer_id: str, elapsed: int, size: int, rng: np.random.Generator) -> np.ndarray:
        """Sample days-late values conditional on lateness > elapsed (when applicable)."""
        pool = self._pool(customer_id)
        conditioned = elapsed >= pool.min()
        if conditioned:
            tail = pool[pool > elapsed]
            if len(tail) == 0:
                # nothing in history this late: assume payment within 1-3 weeks from now
                return elapsed + rng.integers(1, 22, size=size).astype(float)
            pool = tail
        draws = rng.choice(pool, size=size, replace=True)
        draws = draws + rng.integers(-1, 2, size=size)  # +/-1 day smoothing
        if conditioned:
            draws = np.maximum(draws, elapsed + 1)
        return draws.astype(float)


def naive_paid_dates(due_dates, as_of) -> pd.Series:
    """Naive assumption: customers pay on the due date (overdue -> paid at as_of)."""
    as_of = pd.Timestamp(as_of)
    d = pd.to_datetime(pd.Series(due_dates)).reset_index(drop=True)
    return d.where(d >= as_of, as_of)


@dataclass
class BacktestResult:
    per_origin: pd.DataFrame
    summary: dict


def backtest(history: pd.DataFrame, origins: list[pd.Timestamp], n_weeks: int = N_WEEKS, **model_kw) -> BacktestResult:
    """Rolling-origin backtest.

    At each origin: train on invoices paid before the origin; the test set is
    invoices issued before the origin and paid on/after it (i.e. open AR at
    that date). Compare predicted vs actual payment dates (MAE, days) and the
    weekly bucketed receipts over the horizon (mean absolute weekly error).
    """
    h = history.copy()
    for c in ("invoice_date", "due_date", "paid_date"):
        h[c] = pd.to_datetime(h[c])
    rows = []
    for o in origins:
        o = pd.Timestamp(o)
        train = h[h["paid_date"] < o]
        test = h[(h["invoice_date"] < o) & (h["paid_date"] >= o)]
        if len(train) < 10 or len(test) == 0:
            continue
        m = PaymentModel(**model_kw).fit(train)
        pred = m.predict(test, o)
        actual = pred["paid_date"].reset_index(drop=True)
        p_model = pd.to_datetime(pred["pred_paid_date"]).reset_index(drop=True)
        p_naive = pd.to_datetime(pred["naive_paid_date"]).reset_index(drop=True)
        mae_m = float((p_model - actual).dt.days.abs().mean())
        mae_n = float((p_naive - actual).dt.days.abs().mean())
        amt = pred["amount"].to_numpy()
        act_w = bucket(actual, amt, o, n_weeks)
        mod_w = bucket(p_model, amt, o, n_weeks)
        nai_w = bucket(p_naive, amt, o, n_weeks)
        rows.append(
            {
                "origin": o.date(),
                "n_open": len(test),
                "open_amount": float(amt.sum()),
                "mae_days_model": mae_m,
                "mae_days_naive": mae_n,
                "weekly_mae_model": float(np.abs(mod_w - act_w).mean()),
                "weekly_mae_naive": float(np.abs(nai_w - act_w).mean()),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("backtest produced no evaluable origins")
    summary = {
        "origins": int(len(df)),
        "mae_days_model": float(df["mae_days_model"].mean()),
        "mae_days_naive": float(df["mae_days_naive"].mean()),
        "weekly_mae_model": float(df["weekly_mae_model"].mean()),
        "weekly_mae_naive": float(df["weekly_mae_naive"].mean()),
    }
    summary["mae_days_improvement_pct"] = 100.0 * (1 - summary["mae_days_model"] / summary["mae_days_naive"])
    summary["weekly_mae_improvement_pct"] = 100.0 * (1 - summary["weekly_mae_model"] / summary["weekly_mae_naive"])
    return BacktestResult(df, summary)


def default_origins(as_of, n: int = 8, step_days: int = 28) -> list[pd.Timestamp]:
    """Monthly-ish origins ending at least 13 weeks before ``as_of`` so the
    full horizon of actual payments is observable in the history."""
    last = pd.Timestamp(as_of) - pd.Timedelta(days=7 * N_WEEKS)
    return [last - pd.Timedelta(days=step_days * i) for i in range(n)][::-1]
