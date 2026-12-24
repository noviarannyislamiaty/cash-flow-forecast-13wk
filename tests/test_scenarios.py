import numpy as np
import pytest

from cashflow.forecast import Scenario, run_forecast
from cashflow.scenarios import monte_carlo, run_scenarios, standard_scenarios, top_customer
from tests.conftest import make_mini


def test_top_customer_is_largest_open_balance(inputs):
    top = top_customer(inputs)
    sums = inputs.ar_open.groupby("customer_id")["amount"].sum()
    assert sums[top] == sums.max()


def test_standard_scenarios(inputs):
    sc = standard_scenarios(inputs)
    assert [s.name for s in sc] == ["Base", "Downside", "Upside"]
    assert sc[1].customer_delay_days == {top_customer(inputs): 21}
    assert sc[1].pipeline_scale == 0.8


def test_downside_worse_than_base_worse_than_upside(inputs, model):
    res = run_scenarios(inputs, model, standard_scenarios(inputs))
    b, d, u = (res[k].summary() for k in ("Base", "Downside", "Upside"))
    assert d["total_receipts"] < b["total_receipts"] < u["total_receipts"]
    net = {k: res[k].rf["closing"][-1] - res[k].rf["drawn_close"][-1] for k in res}
    assert net["Downside"] < net["Base"] < net["Upside"]


def test_downside_needs_more_credit(inputs, model):
    res = run_scenarios(inputs, model, standard_scenarios(inputs))
    assert res["Downside"].summary()["interest_paid"] > res["Base"].summary()["interest_paid"]


def test_mc_shapes_and_band_order(inputs, model):
    mc = monte_carlo(inputs, model, n_sims=300, seed=1)
    assert mc.closing.shape == (300, 13)
    b = mc.bands()
    assert (b["P10"] <= b["P50"]).all() and (b["P50"] <= b["P90"]).all()
    assert ((mc.breach_prob >= 0) & (mc.breach_prob <= 1)).all()


def test_mc_reproducible_with_seed(inputs, model):
    a = monte_carlo(inputs, model, n_sims=200, seed=5)
    b = monte_carlo(inputs, model, n_sims=200, seed=5)
    c = monte_carlo(inputs, model, n_sims=200, seed=6)
    assert np.array_equal(a.closing, b.closing)
    assert not np.array_equal(a.closing, c.closing)


def test_mc_degenerate_equals_deterministic():
    # constant lateness (+/-1 day jitter stays in week) and certain pipeline -> MC == deterministic
    from cashflow.behaviour import PaymentModel
    inp = make_mini(pipeline_prob=1.0)
    m = PaymentModel().fit(inp.ar_paid_history)
    det = run_forecast(inp, m)
    mc = monte_carlo(inp, m, n_sims=100, seed=0)
    assert np.allclose(mc.closing, det.rf["closing"])


def test_mc_receipts_mean_close_to_expected_pipeline():
    from cashflow.behaviour import PaymentModel
    inp = make_mini(pipeline_prob=0.5)
    m = PaymentModel().fit(inp.ar_paid_history)
    mc = monte_carlo(inp, m, n_sims=4000, seed=3)
    # final closing = deterministic minus 500 expected pipeline +/- 500 * Bernoulli
    det = run_forecast(inp, m).rf["closing"][-1]
    assert mc.closing[:, -1].mean() == pytest.approx(det, abs=40)
    assert set(np.round(np.unique(mc.closing[:, -1]) - det)) == {-500.0, 500.0}


def test_mc_downside_has_lower_median(inputs, model):
    base = monte_carlo(inputs, model, Scenario("Base"), n_sims=500, seed=2)
    down = monte_carlo(inputs, model, standard_scenarios(inputs)[1], n_sims=500, seed=2)
    assert down.bands()["P50"].iloc[-1] < base.bands()["P50"].iloc[-1]


def test_mc_net_position_definition(inputs, model):
    mc = monte_carlo(inputs, model, n_sims=50, seed=1)
    assert np.allclose(mc.net_position, mc.closing - mc.drawn)
