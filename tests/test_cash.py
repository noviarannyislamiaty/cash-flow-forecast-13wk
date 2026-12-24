import numpy as np
import pytest

from cashflow.cash import CreditLine, alerts, roll_forward


def line(limit=100.0, drawn=0.0, rate=0.0, min_cash=50.0, buffer=10.0):
    return CreditLine(limit, drawn, rate, min_cash, buffer)


def test_hand_calculated_three_weeks():
    rf = roll_forward(100.0, [50, 0, 0], [20, 200, 0], line())
    # w0: 100+50-20 = 130, nothing drawn -> no repay
    assert rf["closing"][0] == pytest.approx(130)
    # w1: 130-200 = -70 -> need 120, draw capped at 100 -> close 30
    assert rf["pre_financing"][1] == pytest.approx(-70)
    assert rf["draw"][1] == pytest.approx(100)
    assert rf["closing"][1] == pytest.approx(30)
    # w2: credit maxed, stays at 30
    assert rf["draw"][2] == 0 and rf["closing"][2] == pytest.approx(30)
    assert rf["drawn_close"][2] == pytest.approx(100)


def test_alert_flags_hand_case():
    rf = roll_forward(100.0, [50, 0, 0], [20, 200, 0], line())
    fl = alerts(rf, 50.0)
    assert fl[0] == "OK"
    assert "BELOW_MIN_CASH" in fl[1] and "CREDIT_DRAW" in fl[1] and "CREDIT_MAXED" in fl[1]
    assert "CREDIT_DRAW" not in fl[2] and "BELOW_MIN_CASH" in fl[2]
    # overdrawn with no credit line
    rf = roll_forward(0.0, [0], [10], line(limit=0))
    assert rf["closing"][0] == -10
    assert alerts(rf, 50.0)[0].startswith("OVERDRAWN")


def test_draw_exactly_to_min_cash():
    rf = roll_forward(60.0, [0], [30], line())
    assert rf["draw"][0] == pytest.approx(20)
    assert rf["closing"][0] == pytest.approx(50)


def test_full_repayment():
    rf = roll_forward(200.0, [0], [0], line(drawn=50))
    # excess over min+buffer = 200-60 = 140 >= 50 -> repay all
    assert rf["repay"][0] == pytest.approx(50)
    assert rf["closing"][0] == pytest.approx(150)
    assert rf["drawn_close"][0] == 0


def test_partial_repayment():
    rf = roll_forward(80.0, [0], [0], line(drawn=50))
    assert rf["repay"][0] == pytest.approx(20)
    assert rf["closing"][0] == pytest.approx(60)
    assert rf["drawn_close"][0] == pytest.approx(30)


def test_no_repay_inside_buffer():
    rf = roll_forward(55.0, [0], [0], line(drawn=50))
    assert rf["repay"][0] == 0 and rf["draw"][0] == 0


def test_weekly_interest_hand_calc():
    # 52,000 drawn at 10% -> 100 per week
    rf = roll_forward(10_000.0, [0, 0], [0, 0], line(limit=100_000, drawn=52_000, rate=0.10, min_cash=0, buffer=1e9))
    assert rf["interest"][0] == pytest.approx(100)
    assert rf["closing"][0] == pytest.approx(9_900)
    assert rf["closing"][1] == pytest.approx(9_800)


def test_interest_on_new_draw_starts_next_week():
    rf = roll_forward(0.0, [0, 0], [5200, 0], line(limit=10_000, rate=0.52, min_cash=0, buffer=1e9))
    assert rf["interest"][0] == 0
    assert rf["draw"][0] == pytest.approx(5200)
    assert rf["interest"][1] == pytest.approx(5200 * 0.52 / 52)


def test_roll_forward_identities():
    rng = np.random.default_rng(1)
    r, d = rng.uniform(0, 100, 13), rng.uniform(0, 120, 13)
    rf = roll_forward(70.0, r, d, line(limit=200, drawn=30, rate=0.08))
    lhs = rf["opening"] + r - d - rf["interest"] + rf["draw"] - rf["repay"]
    assert np.allclose(lhs, rf["closing"])
    assert np.allclose(rf["opening"][1:], rf["closing"][:-1])
    assert np.all(rf["drawn_close"] <= 200 + 1e-9) and np.all(rf["drawn_close"] >= -1e-9)


def test_vectorised_matches_single_paths():
    rng = np.random.default_rng(2)
    r, d = rng.uniform(0, 100, (5, 13)), rng.uniform(0, 100, (5, 13))
    ln = line(limit=150, drawn=20, rate=0.1)
    multi = roll_forward(40.0, r, d, ln)
    for s in range(5):
        single = roll_forward(40.0, r[s], d[s], ln)
        assert np.allclose(multi["closing"][s], single["closing"])
        assert np.allclose(multi["drawn_close"][s], single["drawn_close"])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        roll_forward(0, [1, 2], [1], line())


def test_draw_and_repay_never_same_week():
    rng = np.random.default_rng(3)
    rf = roll_forward(50.0, rng.uniform(0, 100, (50, 13)), rng.uniform(0, 100, (50, 13)), line(limit=500, drawn=100))
    assert not np.any((rf["draw"] > 0) & (rf["repay"] > 0))
