import numpy as np
import pandas as pd
import pytest

from cashflow.forecast import Scenario, expand_recurring, pipeline_expected, run_forecast
from tests.conftest import make_mini


def test_mini_hand_calculated_roll_forward(mini, mini_model):
    fr = run_forecast(mini, mini_model)
    # receipts: invoice due 01-08 +7 late -> 01-15 (week 1) 1000;
    # pipeline 1000 x 0.5 invoiced 01-05 +14 terms +7 late -> 01-26 (week 3) 500
    assert fr.receipts["AR collections"][1] == pytest.approx(1000)
    assert fr.receipts["Pipeline sales"][3] == pytest.approx(500)
    # disbursements: AP 300 on 01-06 (w0), payroll 500 on 01-22 (w2), rent 200 on 02-01 (day 28 -> w4)
    assert fr.disbursements["AP vendors"][0] == pytest.approx(300)
    assert fr.disbursements["Payroll"][2] == pytest.approx(500)
    assert fr.disbursements["Rent"][4] == pytest.approx(200)
    assert fr.disbursements["Rent"].sum() == pytest.approx(600)  # Feb 1, Mar 1, Apr 1 (day 87 -> w12)
    expected = [1700, 2700, 2200, 2700, 2500, 2500]
    assert np.allclose(fr.rf["closing"][:6], expected)
    # March 1 rent (day 56 -> week 8)
    assert fr.disbursements["Rent"][8] == pytest.approx(200)
    assert fr.disbursements["Rent"][12] == pytest.approx(200)
    assert fr.rf["closing"][-1] == pytest.approx(2100)


def test_mini_alert_when_below_min_without_credit():
    inp = make_mini(balance=1100.0)
    from cashflow.behaviour import PaymentModel
    fr = run_forecast(inp, PaymentModel().fit(inp.ar_paid_history))
    # w0: 1100-300 = 800 < 1000 and no credit line
    assert fr.rf["closing"][0] == pytest.approx(800)
    assert fr.flags[0] == "BELOW_MIN_CASH,CREDIT_MAXED"


def test_mini_credit_line_tops_up():
    inp = make_mini(balance=1100.0, credit_limit=5000.0)
    from cashflow.behaviour import PaymentModel
    fr = run_forecast(inp, PaymentModel().fit(inp.ar_paid_history))
    assert fr.rf["draw"][0] == pytest.approx(200)
    assert fr.rf["closing"][0] == pytest.approx(1000)
    # week 1 receives 1000 -> pre 2000, repay full 200
    assert fr.rf["repay"][1] == pytest.approx(200)
    assert fr.rf["closing"][1] == pytest.approx(1800)


def test_customer_delay_scenario_moves_receipt(mini, mini_model):
    fr = run_forecast(mini, mini_model, Scenario("late", customer_delay_days={"K1": 14}))
    assert fr.receipts["AR collections"][1] == 0
    assert fr.receipts["AR collections"][3] == pytest.approx(1000)


def test_early_shift_never_before_as_of(mini, mini_model):
    fr = run_forecast(mini, mini_model, Scenario("early", all_delay_days=-60))
    assert fr.receipts["AR collections"][0] == pytest.approx(1000)
    assert (pd.to_datetime(fr.ar_pred["scenario_paid_date"]) >= mini.bank.as_of).all()


def test_pipeline_expected_value(mini, mini_model):
    p = pipeline_expected(mini, mini_model, Scenario(pipeline_scale=0.8))
    assert p.loc[0, "exp_amount"] == pytest.approx(1000 * 0.8 * 0.5)


def test_pipeline_prob_scale_capped(mini, mini_model):
    p = pipeline_expected(mini, mini_model, Scenario(pipeline_prob_scale=3.0))
    assert p.loc[0, "win_prob"] == 1.0


def test_disbursement_scale(mini, mini_model):
    fr = run_forecast(mini, mini_model, Scenario(disbursement_scale=1.5))
    assert fr.disbursements["Payroll"][2] == pytest.approx(750)
    assert fr.disbursements["AP vendors"][0] == pytest.approx(300)  # AP not scaled


def test_expand_recurring_monthly_quarterly_weekly():
    as_of = pd.Timestamp("2027-01-04")
    rec = pd.DataFrame({
        "name": ["m", "q", "w", "end"], "category": ["Rent", "Insurance", "Fuel", "Sub"],
        "amount": [1.0, 2.0, 3.0, 4.0], "frequency": ["monthly", "quarterly", "weekly", "monthly"],
        "day": [31, 20, 2, 10],
        "start_date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-20"), pd.Timestamp("2026-01-01"),
                       pd.Timestamp("2026-01-01")],
        "end_date": [pd.NaT, pd.NaT, pd.NaT, pd.Timestamp("2027-01-31")],
    })
    e = expand_recurring(rec, as_of)
    m = e[e["name"] == "m"]["date"].tolist()
    assert m == [pd.Timestamp("2027-01-31"), pd.Timestamp("2027-02-28"), pd.Timestamp("2027-03-31")]
    assert e[e["name"] == "q"]["date"].tolist() == [pd.Timestamp("2027-01-20")]
    w = e[e["name"] == "w"]
    assert len(w) == 13 and (w["date"].dt.dayofweek == 2).all()
    assert e[e["name"] == "end"]["date"].tolist() == [pd.Timestamp("2027-01-10")]


def test_expand_recurring_bad_frequency():
    rec = pd.DataFrame({"name": ["x"], "category": ["c"], "amount": [1.0], "frequency": ["daily"], "day": [1],
                        "start_date": [pd.Timestamp("2026-01-01")], "end_date": [pd.NaT]})
    with pytest.raises(ValueError):
        expand_recurring(rec, pd.Timestamp("2027-01-04"))


def test_base_forecast_shapes(inputs, model):
    fr = run_forecast(inputs, model)
    assert len(fr.labels) == 13 and len(fr.flags) == 13
    for v in list(fr.receipts.values()) + list(fr.disbursements.values()):
        assert v.shape == (13,)


def test_base_roll_forward_identity(inputs, model):
    fr = run_forecast(inputs, model)
    rf = fr.rf
    lhs = rf["opening"] + fr.total_receipts - fr.total_disbursements - rf["interest"] + rf["draw"] - rf["repay"]
    assert np.allclose(lhs, rf["closing"])
    assert rf["opening"][0] == inputs.bank.balance


def test_ar_receipts_not_more_than_open_ar(inputs, model):
    fr = run_forecast(inputs, model)
    assert fr.receipts["AR collections"].sum() <= inputs.ar_open["amount"].sum() + 1e-6


def test_ap_due_policy_pays_all_open_bills_in_horizon(inputs, model):
    fr = run_forecast(inputs, model)
    assert fr.disbursements["AP vendors"].sum() == pytest.approx(inputs.ap_open["amount"].sum())


def test_payroll_total_matches_calendar(inputs, model):
    fr = run_forecast(inputs, model)
    as_of = inputs.bank.as_of
    end = as_of + pd.Timedelta(days=91)
    p = inputs.payroll[(inputs.payroll["pay_date"] >= as_of) & (inputs.payroll["pay_date"] < end)]
    total = fr.disbursements["Payroll"].sum() + fr.disbursements["Payroll taxes"].sum()
    assert total == pytest.approx(p["amount"].sum())


def test_table_rows_and_closing(inputs, model):
    fr = run_forecast(inputs, model)
    t = fr.table()
    assert t.shape[1] == 13
    for row in ("Opening cash", "Total receipts", "Total disbursements", "Closing cash", "Credit line balance"):
        assert row in t.index
    net = t.loc["Total receipts"] - t.loc["Total disbursements"]
    assert np.allclose(t.loc["Opening cash"] + net + t.loc["Credit line draw"] + t.loc["Credit line repayment"],
                       t.loc["Closing cash"])


def test_summary_keys_and_consistency(inputs, model):
    s = run_forecast(inputs, model).summary()
    assert s["ending_cash"] <= s["lowest_closing_cash"] or s["lowest_closing_cash"] <= s["ending_cash"]
    assert s["weeks_below_min"] >= 0 and s["peak_credit_balance"] <= inputs.bank.credit_limit + 1e-6
    assert {"scenario", "ending_cash", "interest_paid", "discount_savings"} <= set(s)


def test_closing_never_below_min_while_headroom_left(inputs, model):
    fr = run_forecast(inputs, model)
    rf = fr.rf
    has_room = rf["headroom"] > 1e-6
    assert np.all(rf["closing"][has_room] >= inputs.bank.min_cash - 1e-6)


def test_discount_policy_reduces_ap_spend(inputs, model):
    base = run_forecast(inputs, model, Scenario(ap_policy="due"))
    disc = run_forecast(inputs, model, Scenario(ap_policy="discount_with_credit"))
    assert disc.disbursements["AP vendors"].sum() <= base.disbursements["AP vendors"].sum()
    assert disc.summary()["discount_savings"] == pytest.approx(
        base.disbursements["AP vendors"].sum() - disc.disbursements["AP vendors"].sum())
