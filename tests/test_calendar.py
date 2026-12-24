import numpy as np
import pandas as pd

from cashflow.calendar import bucket, week_index, week_labels, week_starts

AS_OF = pd.Timestamp("2027-01-04")


def test_week_starts_are_seven_days_apart():
    ws = week_starts(AS_OF)
    assert len(ws) == 13
    assert all((b - a).days == 7 for a, b in zip(ws, ws[1:]))


def test_week_index_boundaries():
    d = lambda n: AS_OF + pd.Timedelta(days=n)  # noqa: E731
    idx = week_index([AS_OF, d(6), d(7), d(-40), d(90), d(91)], AS_OF)
    # as-of and day 6 -> week 0; day 7 -> week 1; overdue -> week 0; day 90 -> week 12; day 91 -> beyond (13)
    assert list(idx) == [0, 0, 1, 0, 12, 13]


def test_bucket_sums_and_drops_beyond_horizon():
    dates = [AS_OF, AS_OF + pd.Timedelta(days=1), AS_OF + pd.Timedelta(days=8), AS_OF + pd.Timedelta(days=200)]
    b = bucket(dates, [10, 5, 7, 999], AS_OF)
    assert b.shape == (13,)
    assert b[0] == 15 and b[1] == 7
    assert b.sum() == 22


def test_bucket_time_component_ignored():
    b = bucket([AS_OF + pd.Timedelta(hours=23)], [1.0], AS_OF)
    assert b[0] == 1.0


def test_labels_and_custom_horizon():
    labs = week_labels(AS_OF)
    assert labs[0] == "W1 04 Jan" and labs[-1].startswith("W13")
    assert bucket([AS_OF], [1], AS_OF, n_weeks=4).shape == (4,)
    assert np.array_equal(week_index([AS_OF + pd.Timedelta(days=60)], AS_OF, n_weeks=4), [4])
