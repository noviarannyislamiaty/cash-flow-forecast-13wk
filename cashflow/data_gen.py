"""Seeded synthetic data for the fictional client "Saltmeadow Joinery Co.".

Every number produced here is synthetic. Customer and vendor names are invented.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AS_OF = pd.Timestamp("2026-12-28")  # a Monday: start of forecast week 1

# customer_id, name, terms, mean days late vs due, std of lateness, monthly invoices, avg size
CUSTOMERS = [
    ("C01", "Harbourline Builders (fictional)", 30, 18.0, 6.0, 6, 9500.0),
    ("C02", "Pinecrest Homes (fictional)", 30, 2.0, 3.0, 5, 6200.0),
    ("C03", "Kestrel Fit-Out Ltd (fictional)", 45, 9.0, 8.0, 4, 7800.0),
    ("C04", "Old Quay Interiors (fictional)", 30, -3.0, 2.0, 3, 3100.0),
    ("C05", "Brambleside Developments (fictional)", 60, 25.0, 10.0, 2, 14500.0),
    ("C06", "Willowmere Kitchens (fictional)", 30, 5.0, 4.0, 4, 2600.0),
    ("C07", "Northgate Schools Trust (fictional)", 30, 12.0, 5.0, 1, 11000.0),
    ("C08", "Copperfield Retail (fictional)", 14, 1.0, 2.0, 3, 1800.0),
]

VENDORS = [
    ("Ashgrove Timber Supply (fictional)", "Materials", 30, 0.02, 10),
    ("Ferncliff Hardware (fictional)", "Materials", 30, 0.0, 0),
    ("Mistral Finishes (fictional)", "Materials", 45, 0.015, 15),
    ("Cobble Lane Haulage (fictional)", "Subcontractors", 14, 0.0, 0),
    ("Tidewater Utilities (fictional)", "Utilities", 21, 0.0, 0),
    ("Lantern Joinery Subcontract (fictional)", "Subcontractors", 30, 0.01, 7),
]


def _ar_history(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    start = AS_OF - pd.Timedelta(days=730)
    n = 0
    for cid, _name, terms, mu, sd, per_month, size in CUSTOMERS:
        n_inv = int(per_month * 24)
        offsets = np.sort(rng.integers(0, 730 - 1, size=n_inv))
        for off in offsets:
            inv_date = start + pd.Timedelta(days=int(off))
            due = inv_date + pd.Timedelta(days=terms)
            late = int(round(rng.normal(mu, sd)))
            # occasional very late payment (dispute)
            if rng.random() < 0.04:
                late += int(rng.integers(20, 45))
            paid = due + pd.Timedelta(days=late)
            if paid < inv_date:
                paid = inv_date
            amount = round(float(rng.lognormal(np.log(size), 0.35)), 2)
            n += 1
            rows.append((f"INV{n:05d}", cid, inv_date, due, amount, paid))
    df = pd.DataFrame(rows, columns=["invoice_id", "customer_id", "invoice_date", "due_date", "amount", "paid_date"])
    return df


def generate(out_dir: str | Path, seed: int = 20261223) -> dict[str, pd.DataFrame]:
    """Generate all input CSVs into ``out_dir`` and return them as DataFrames."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    customers = pd.DataFrame(
        [(c[0], c[1], c[2]) for c in CUSTOMERS], columns=["customer_id", "name", "terms_days"]
    )

    hist = _ar_history(rng)
    # invoices issued before AS_OF and paid on/after AS_OF are "open"; paid before are history
    is_open = (hist["invoice_date"] < AS_OF) & (hist["paid_date"] >= AS_OF)
    ar_paid = hist[(hist["paid_date"] < AS_OF)].copy()
    ar_open = hist[is_open].drop(columns=["paid_date"]).copy()
    # actual future settlement dates of open invoices are kept apart (only for reference, not used by model)

    # --- AP open bills ---
    ap_rows = []
    k = 0
    for vendor, cat, terms, disc, disc_days in VENDORS:
        n_bills = int(rng.integers(3, 7))
        for _ in range(n_bills):
            bill_date = AS_OF - pd.Timedelta(days=int(rng.integers(0, terms + 5)))
            k += 1
            base = {"Materials": 5200, "Subcontractors": 4200, "Utilities": 900}[cat]
            amt = round(float(rng.lognormal(np.log(base), 0.3)), 2)
            ap_rows.append(
                (f"BILL{k:04d}", vendor, cat, bill_date, bill_date + pd.Timedelta(days=terms), amt, disc, disc_days)
            )
    ap_open = pd.DataFrame(
        ap_rows,
        columns=["bill_id", "vendor", "category", "bill_date", "due_date", "amount", "discount_pct", "discount_days"],
    )

    # --- payroll: biweekly Fridays, plus monthly payroll tax remittance ---
    pay_rows = []
    first_friday = AS_OF + pd.Timedelta(days=4)
    for i in range(0, 7):
        d = first_friday + pd.Timedelta(days=14 * i)
        pay_rows.append((d, "Payroll", 21400.0 + 150.0 * i))
    for m in pd.date_range(AS_OF, periods=4, freq="MS"):
        pay_rows.append((m + pd.Timedelta(days=21), "Payroll taxes", 6900.0))
    payroll = pd.DataFrame(pay_rows, columns=["pay_date", "category", "amount"]).sort_values("pay_date")

    recurring = pd.DataFrame(
        [
            ("Workshop rent", "Rent", 7800.0, "monthly", 1, AS_OF - pd.Timedelta(days=400), pd.NaT),
            ("Equipment loan", "Loan repayments", 3250.0, "monthly", 15, AS_OF - pd.Timedelta(days=300), pd.NaT),
            ("Van lease", "Loan repayments", 1150.0, "monthly", 5, AS_OF - pd.Timedelta(days=200), pd.NaT),
            ("CAD & accounting software", "Subscriptions", 640.0, "monthly", 10, AS_OF - pd.Timedelta(days=500), pd.NaT),
            ("Insurance premium", "Insurance", 4200.0, "quarterly", 20, pd.Timestamp("2026-10-20"), pd.NaT),
            ("Fuel cards", "Vehicle & fuel", 520.0, "weekly", 0, AS_OF - pd.Timedelta(days=100), pd.NaT),
            # new material purchases not yet billed, paid on ~30-day terms -> starts in week 4
            ("Forecast timber purchases", "Materials", 6500.0, "weekly", 0, AS_OF + pd.Timedelta(days=21), pd.NaT),
        ],
        columns=["name", "category", "amount", "frequency", "day", "start_date", "end_date"],
    )

    pipe_rows = []
    for j in range(14):
        cid = CUSTOMERS[int(rng.integers(0, len(CUSTOMERS)))][0]
        amt = round(float(rng.uniform(4000, 22000)), 2)
        prob = float(rng.choice([0.25, 0.5, 0.6, 0.75, 0.9]))
        inv = AS_OF + pd.Timedelta(days=int(rng.integers(3, 60)))
        pipe_rows.append((f"DEAL{j + 1:03d}", cid, amt, prob, inv))
    pipeline = pd.DataFrame(pipe_rows, columns=["deal_id", "customer_id", "amount", "probability", "expected_invoice_date"])

    bank = pd.DataFrame(
        [
            {
                "as_of_date": AS_OF,
                "balance": 38500.0,
                "min_cash": 25000.0,
                "credit_line_limit": 60000.0,
                "credit_line_drawn": 10000.0,
                "credit_line_rate": 0.105,
                "repay_buffer": 10000.0,
            }
        ]
    )

    frames = {
        "customers": customers,
        "ar_paid_history": ar_paid,
        "ar_open": ar_open,
        "ap_open": ap_open,
        "payroll": payroll,
        "recurring": recurring,
        "pipeline": pipeline,
        "bank": bank,
    }
    for name, df in frames.items():
        df.to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    return frames
