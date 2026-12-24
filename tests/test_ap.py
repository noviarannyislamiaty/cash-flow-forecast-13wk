import numpy as np
import pandas as pd
import pytest

from cashflow.ap import discount_apr, schedule, schedule_due

AS_OF = pd.Timestamp("2027-01-04")


def bills():
    # 2/10 net 30 bill issued on as_of: discount deadline 01-14 (week 1), due 02-03 (week 4)
    return pd.DataFrame({
        "bill_id": ["B1", "B2"], "vendor": ["V1 (fictional)", "V2 (fictional)"], "category": ["Materials"] * 2,
        "bill_date": [AS_OF, AS_OF - pd.Timedelta(days=40)],
        "due_date": [AS_OF + pd.Timedelta(days=30), AS_OF - pd.Timedelta(days=10)],
        "amount": [1000.0, 500.0], "discount_pct": [0.02, 0.0], "discount_days": [10, 0],
    })


def run(policy, opening, headroom=0.0, rate=0.0, min_cash=100.0):
    z = np.zeros(13)
    return schedule(bills(), AS_OF, policy, opening, z, z, min_cash, credit_headroom=headroom, credit_rate=rate)


def test_discount_apr_2_10_net_30():
    assert discount_apr(0.02, 10, 30) == pytest.approx(0.02 / 0.98 * 365 / 20)
    assert discount_apr(0.02, 10, 30) == pytest.approx(0.3724, abs=1e-4)


def test_discount_apr_zero_cases():
    assert discount_apr(0.0, 10, 30) == 0.0
    assert discount_apr(0.02, 30, 30) == 0.0


def test_schedule_due_overdue_paid_at_as_of():
    s = schedule_due(bills(), AS_OF)
    assert s.loc[1, "pay_date"] == AS_OF
    assert s.loc[0, "pay_date"] == AS_OF + pd.Timedelta(days=30)
    assert (s["pay_amount"] == s["amount"]).all()
    assert not s["discount_taken"].any()


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        run("pay_whenever", 10_000)


def test_discount_taken_when_cash_allows():
    s = run("discount_cash_only", 10_000)
    b1 = s.set_index("bill_id").loc["B1"]
    assert bool(b1["discount_taken"])
    assert b1["pay_amount"] == pytest.approx(980.0)
    assert b1["pay_date"] == AS_OF + pd.Timedelta(days=10)
    assert b1["discount_saving"] == pytest.approx(20.0)


def test_discount_skipped_when_cash_tight():
    # opening 1600: overdue 500 paid w0 -> 1100; paying 980 early -> 120... min 100 ok? use min 200
    s = run("discount_cash_only", 1600, min_cash=200)
    assert not s.set_index("bill_id").loc["B1", "discount_taken"]


def test_discount_with_credit_uses_headroom():
    s = run("discount_with_credit", 1600, headroom=5000, rate=0.10, min_cash=200)
    assert s.set_index("bill_id").loc["B1", "discount_taken"]


def test_discount_with_credit_rejected_if_credit_dearer():
    s = run("discount_with_credit", 1600, headroom=5000, rate=0.50, min_cash=200)
    assert not s.set_index("bill_id").loc["B1", "discount_taken"]


def test_expired_discount_not_taken():
    b = bills()
    b.loc[0, "bill_date"] = AS_OF - pd.Timedelta(days=15)  # deadline passed
    z = np.zeros(13)
    s = schedule(b, AS_OF, "discount_cash_only", 1e6, z, z, 0.0)
    assert not s["discount_taken"].any()


def test_due_policy_total_equals_bill_total(inputs):
    z = np.zeros(13)
    s = schedule(inputs.ap_open, inputs.bank.as_of, "due", 0, z, z, 0)
    assert s["pay_amount"].sum() == pytest.approx(inputs.ap_open["amount"].sum())


def test_discount_policy_never_pays_more(inputs):
    z = np.zeros(13)
    s = schedule(inputs.ap_open, inputs.bank.as_of, "discount_cash_only", 1e7, z, z, 0)
    assert s["pay_amount"].sum() <= inputs.ap_open["amount"].sum()
    assert (s.loc[s["discount_taken"], "pay_date"] < pd.to_datetime(s.loc[s["discount_taken"], "due_date"])).all()
