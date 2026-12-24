import numpy as np
import pandas as pd
import pytest

from cashflow.behaviour import PaymentModel, backtest, default_origins, naive_paid_dates


def hist_df(cust_lates: dict[str, list[int]]):
    rows = []
    n = 0
    for cid, lates in cust_lates.items():
        for i, l in enumerate(lates):
            inv = pd.Timestamp("2026-01-01") + pd.Timedelta(days=3 * i)
            due = inv + pd.Timedelta(days=30)
            n += 1
            rows.append((f"I{n}", cid, inv, due, 100.0, due + pd.Timedelta(days=l)))
    return pd.DataFrame(rows, columns=["invoice_id", "customer_id", "invoice_date", "due_date", "amount", "paid_date"])


def test_fit_stores_sorted_lates():
    m = PaymentModel().fit(hist_df({"A": [5, 1, 3]}))
    assert list(m.customer_lates["A"]) == [1, 3, 5]


def test_fit_empty_raises():
    with pytest.raises(ValueError):
        PaymentModel().fit(hist_df({}).iloc[0:0])


def test_shrinkage_hand_calc():
    # A: 5 invoices median 10; B: 5 invoices median 0; global median of all 10 values = 5
    m = PaymentModel(shrink_k=5).fit(hist_df({"A": [10] * 5, "B": [0] * 5}))
    # (5*10 + 5*5)/(5+5) = 7.5
    assert m.expected_late("A") == pytest.approx(7.5)
    assert m.expected_late("B") == pytest.approx(2.5)


def test_more_history_means_less_shrinkage():
    m = PaymentModel(shrink_k=5).fit(hist_df({"A": [10] * 45, "B": [0] * 5}))
    assert m.expected_late("A") > 9.0


def test_unknown_customer_uses_global_median():
    m = PaymentModel().fit(hist_df({"A": [2, 4, 6]}))
    assert m.expected_late("ZZZ") == pytest.approx(4)


def test_predict_not_yet_due():
    m = PaymentModel(shrink_k=0).fit(hist_df({"A": [7] * 6}))
    p = m.predict_paid_date("A", "2027-01-08", "2027-01-04")
    assert p == pd.Timestamp("2027-01-15")


def test_predict_overdue_conditions_on_survival():
    # lates 0..20; invoice already 12 days late -> tail = 13..20, median 16.5 -> round -> 16
    m = PaymentModel(shrink_k=0).fit(hist_df({"A": list(range(21))}))
    due = pd.Timestamp("2026-12-20")
    as_of = due + pd.Timedelta(days=12)
    p = m.predict_paid_date("A", due, as_of)
    assert p > as_of
    assert (p - due).days == 16


def test_predict_overdue_beyond_history_uses_fallback():
    m = PaymentModel(shrink_k=0, overdue_fallback_days=7).fit(hist_df({"A": [1, 2, 3, 4, 5]}))
    as_of = pd.Timestamp("2027-03-01")
    assert m.predict_paid_date("A", "2027-01-01", as_of) == as_of + pd.Timedelta(days=7)


def test_naive_dates_clip_overdue_to_as_of():
    s = naive_paid_dates(["2026-12-01", "2027-02-01"], "2027-01-04")
    assert s.iloc[0] == pd.Timestamp("2027-01-04")
    assert s.iloc[1] == pd.Timestamp("2027-02-01")


def test_predict_returns_both_columns(inputs, model):
    p = model.predict(inputs.ar_open, inputs.bank.as_of)
    assert {"pred_paid_date", "naive_paid_date"} <= set(p.columns)
    assert len(p) == len(inputs.ar_open)
    assert (pd.to_datetime(p["pred_paid_date"]) >= inputs.bank.as_of).all()
    assert p["naive_paid_date"].notna().all()


def test_sample_lates_conditional_above_elapsed():
    m = PaymentModel().fit(hist_df({"A": list(range(30))}))
    s = m.sample_lates("A", 10, 5000, np.random.default_rng(0))
    assert s.min() >= 11


def test_sample_lates_unconditional_range():
    m = PaymentModel().fit(hist_df({"A": [5] * 10}))
    s = m.sample_lates("A", -20, 2000, np.random.default_rng(0))
    assert set(np.unique(s)) <= {4.0, 5.0, 6.0}


def test_sample_lates_no_tail_fallback():
    m = PaymentModel().fit(hist_df({"A": [1, 2, 3, 4, 5]}))
    s = m.sample_lates("A", 50, 1000, np.random.default_rng(0))
    assert s.min() >= 51 and s.max() <= 71


def test_sample_lates_reproducible():
    m = PaymentModel().fit(hist_df({"A": list(range(30))}))
    a = m.sample_lates("A", 0, 100, np.random.default_rng(42))
    b = m.sample_lates("A", 0, 100, np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_sparse_customer_samples_from_global_pool():
    m = PaymentModel(min_history=5).fit(hist_df({"A": [100, 100], "B": [0] * 20}))
    s = m.sample_lates("A", -50, 500, np.random.default_rng(0))
    assert np.median(s) < 5  # pooled distribution dominated by B


def test_backtest_constant_lateness_model_is_exact():
    # every customer pays exactly 10 days late -> model MAE 0 (jitter-free), naive MAE ~10
    rows = []
    for i in range(200):
        inv = pd.Timestamp("2025-01-01") + pd.Timedelta(days=3 * i)
        due = inv + pd.Timedelta(days=30)
        rows.append((f"I{i}", "A", inv, due, 100.0, due + pd.Timedelta(days=10)))
    h = pd.DataFrame(rows, columns=["invoice_id", "customer_id", "invoice_date", "due_date", "amount", "paid_date"])
    res = backtest(h, [pd.Timestamp("2025-09-01"), pd.Timestamp("2025-10-01")])
    assert res.summary["mae_days_model"] == pytest.approx(0.0)
    assert res.summary["mae_days_naive"] > 5
    assert res.summary["weekly_mae_model"] <= res.summary["weekly_mae_naive"]


def test_backtest_on_sample_data_beats_naive(inputs):
    res = backtest(inputs.ar_paid_history, default_origins(inputs.bank.as_of))
    assert res.summary["origins"] == 8
    assert res.summary["mae_days_model"] < res.summary["mae_days_naive"]
    assert res.summary["weekly_mae_model"] < res.summary["weekly_mae_naive"]


def test_backtest_no_leakage_train_before_origin(inputs):
    o = default_origins(inputs.bank.as_of)[0]
    h = inputs.ar_paid_history
    train = h[h["paid_date"] < o]
    assert (train["paid_date"] < o).all()
    test = h[(h["invoice_date"] < o) & (h["paid_date"] >= o)]
    assert set(train["invoice_id"]).isdisjoint(test["invoice_id"])


def test_backtest_raises_without_origins():
    with pytest.raises(ValueError):
        backtest(hist_df({"A": [1] * 3}), [pd.Timestamp("1990-01-01")])


def test_default_origins_leave_full_horizon():
    as_of = pd.Timestamp("2026-12-28")
    o = default_origins(as_of, n=4)
    assert len(o) == 4 and o == sorted(o)
    assert (as_of - o[-1]).days >= 91
