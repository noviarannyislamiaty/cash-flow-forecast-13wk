"""Week bucketing for a 13-week rolling horizon."""
from __future__ import annotations

import numpy as np
import pandas as pd

N_WEEKS = 13


def week_starts(as_of: pd.Timestamp, n_weeks: int = N_WEEKS) -> list[pd.Timestamp]:
    as_of = pd.Timestamp(as_of).normalize()
    return [as_of + pd.Timedelta(days=7 * i) for i in range(n_weeks)]


def week_index(dates, as_of: pd.Timestamp, n_weeks: int = N_WEEKS) -> np.ndarray:
    """Map dates to week index 0..n_weeks-1.

    Dates before ``as_of`` (overdue items) fall in week 0; dates beyond the
    horizon get index ``n_weeks`` (meaning "beyond horizon").
    """
    as_of = pd.Timestamp(as_of).normalize()
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    days = (d - as_of).dt.days.to_numpy()
    idx = np.floor_divide(days, 7)
    idx = np.clip(idx, 0, n_weeks)
    return idx.astype(int)


def bucket(dates, amounts, as_of: pd.Timestamp, n_weeks: int = N_WEEKS) -> np.ndarray:
    """Sum amounts into weekly buckets; amounts beyond the horizon are dropped."""
    idx = week_index(dates, as_of, n_weeks)
    out = np.zeros(n_weeks + 1)
    np.add.at(out, idx, np.asarray(amounts, dtype=float))
    return out[:n_weeks]


def week_labels(as_of: pd.Timestamp, n_weeks: int = N_WEEKS) -> list[str]:
    return [f"W{i + 1} {d:%d %b}" for i, d in enumerate(week_starts(as_of, n_weeks))]
