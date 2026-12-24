import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cashflow.behaviour import PaymentModel  # noqa: E402
from cashflow.io import Bank, Inputs, load_inputs  # noqa: E402

DATA = ROOT / "data"


@pytest.fixture(scope="session")
def inputs():
    return load_inputs(DATA)


@pytest.fixture(scope="session")
def model(inputs):
    return PaymentModel().fit(inputs.ar_paid_history)


def make_mini(pipeline_prob=0.5, credit_limit=0.0, balance=2000.0) -> Inputs:
    """Tiny hand-checkable dataset. As-of Monday 2027-01-04.

    Customer K1 always paid exactly 7 days late (10 invoices) -> expected late = 7.
    """
    as_of = pd.Timestamp("2027-01-04")
    hist = pd.DataFrame({
        "invoice_id": [f"H{i}" for i in range(10)],
        "customer_id": ["K1"] * 10,
        "invoice_date": [pd.Timestamp("2026-06-01") + pd.Timedelta(days=10 * i) for i in range(10)],
    })
    hist["due_date"] = hist["invoice_date"] + pd.Timedelta(days=14)
    hist["paid_date"] = hist["due_date"] + pd.Timedelta(days=7)
    hist["amount"] = 100.0
    return Inputs(
        customers=pd.DataFrame({"customer_id": ["K1"], "name": ["Test Co (fictional)"], "terms_days": [14]}),
        ar_paid_history=hist,
        ar_open=pd.DataFrame({"invoice_id": ["O1"], "customer_id": ["K1"],
                              "invoice_date": [pd.Timestamp("2026-12-25")], "due_date": [pd.Timestamp("2027-01-08")],
                              "amount": [1000.0]}),
        ap_open=pd.DataFrame({"bill_id": ["B1"], "vendor": ["V (fictional)"], "category": ["Materials"],
                              "bill_date": [pd.Timestamp("2026-12-07")], "due_date": [pd.Timestamp("2027-01-06")],
                              "amount": [300.0], "discount_pct": [0.0], "discount_days": [0]}),
        payroll=pd.DataFrame({"pay_date": [pd.Timestamp("2027-01-22")], "category": ["Payroll"], "amount": [500.0]}),
        recurring=pd.DataFrame({"name": ["Rent"], "category": ["Rent"], "amount": [200.0], "frequency": ["monthly"],
                                "day": [1], "start_date": [pd.Timestamp("2026-01-01")], "end_date": [pd.NaT]}),
        pipeline=pd.DataFrame({"deal_id": ["D1"], "customer_id": ["K1"], "amount": [1000.0],
                               "probability": [pipeline_prob], "expected_invoice_date": [pd.Timestamp("2027-01-05")]}),
        bank=Bank(as_of=as_of, balance=balance, min_cash=1000.0, credit_limit=credit_limit, credit_drawn=0.0,
                  credit_rate=0.0, repay_buffer=0.0),
    )


@pytest.fixture
def mini():
    return make_mini()


@pytest.fixture
def mini_model(mini):
    return PaymentModel().fit(mini.ar_paid_history)
