"""Weekly cash roll-forward with a revolving credit line.

Rules (per week, in order):
1. interest = credit drawn at start of week * annual rate / 52 (paid as a disbursement)
2. pre-financing close = opening + receipts - disbursements - interest
3. if pre-financing close < min_cash: draw min(min_cash - pre_close, available headroom)
4. elif pre-financing close > min_cash + repay_buffer and a balance is drawn:
   repay min(drawn, pre_close - (min_cash + repay_buffer))
5. closing = pre_close + draw - repay; next week's opening = closing

Works on arrays shaped (W,) or (S, W) so Monte Carlo paths are vectorised.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CreditLine:
    limit: float
    drawn: float
    rate: float
    min_cash: float
    repay_buffer: float


def roll_forward(opening: float, receipts, disbursements, line: CreditLine) -> dict[str, np.ndarray]:
    r = np.asarray(receipts, dtype=float)
    d = np.asarray(disbursements, dtype=float)
    if r.shape != d.shape:
        raise ValueError("receipts and disbursements must have the same shape")
    lead = r.shape[:-1]
    W = r.shape[-1]
    keys = ["opening", "receipts", "disbursements", "interest", "pre_financing", "draw", "repay", "closing",
            "drawn_close", "headroom"]
    out = {k: np.zeros(r.shape) for k in keys}
    cash = np.full(lead, float(opening))
    drawn = np.full(lead, float(line.drawn))
    for w in range(W):
        interest = drawn * line.rate / 52.0
        pre = cash + r[..., w] - d[..., w] - interest
        available = np.maximum(line.limit - drawn, 0.0)
        need = np.maximum(line.min_cash - pre, 0.0)
        draw = np.minimum(need, available)
        excess = np.maximum(pre - (line.min_cash + line.repay_buffer), 0.0)
        repay = np.where(need > 0, 0.0, np.minimum(drawn, excess))
        close = pre + draw - repay
        out["opening"][..., w] = cash
        out["receipts"][..., w] = r[..., w]
        out["disbursements"][..., w] = d[..., w]
        out["interest"][..., w] = interest
        out["pre_financing"][..., w] = pre
        out["draw"][..., w] = draw
        out["repay"][..., w] = repay
        out["closing"][..., w] = close
        drawn = drawn + draw - repay
        out["drawn_close"][..., w] = drawn
        out["headroom"][..., w] = line.limit - drawn
        cash = close
    return out


def alerts(rf: dict[str, np.ndarray], min_cash: float) -> list[str]:
    """Human-readable alert flag per week for a single (1-D) path."""
    flags = []
    for w in range(rf["closing"].shape[-1]):
        c = rf["closing"][w]
        parts = []
        if c < 0:
            parts.append("OVERDRAWN")
        elif c < min_cash - 1e-6:
            parts.append("BELOW_MIN_CASH")
        if rf["draw"][w] > 0:
            parts.append("CREDIT_DRAW")
        if rf["repay"][w] > 0:
            parts.append("CREDIT_REPAY")
        if rf["headroom"][w] <= 1e-6:
            parts.append("CREDIT_MAXED")
        flags.append(",".join(parts) if parts else "OK")
    return flags
