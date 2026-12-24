"""PNG charts (matplotlib, static)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .forecast import ForecastResult  # noqa: E402
from .scenarios import MonteCarloResult  # noqa: E402

BLUE, BLUE_LIGHT, BLUE_MID = "#257de0", "#b6d5f8", "#84b9f3"
ORANGE, AQUA, CRITICAL = "#f47230", "#00b894", "#dc3c3d"
INK, INK2 = "#191919", "#666666"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))


def fan_chart(path: str | Path, base: ForecastResult, mc: MonteCarloResult, scenarios: dict[str, ForecastResult] | None = None) -> Path:
    """Cash runway fan chart on net cash position (cash minus credit-line balance)."""
    x = np.arange(1, len(base.labels) + 1)
    b = mc.bands("net_position")
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=130)
    ax.fill_between(x, b["P10"], b["P90"], color=BLUE_LIGHT, linewidth=0, label="Monte Carlo P10-P90")
    ax.plot(x, b["P50"], color=BLUE, linewidth=2, label="Monte Carlo P50")
    det = base.rf["closing"] - base.rf["drawn_close"]
    ax.plot(x, det, color=INK, linewidth=1.5, linestyle="--", label="Deterministic base")
    if scenarios and "Downside" in scenarios:
        d = scenarios["Downside"]
        ax.plot(x, d.rf["closing"] - d.rf["drawn_close"], color=ORANGE, linewidth=1.5, label="Downside scenario")
    ax.axhline(base.min_cash, color=CRITICAL, linewidth=1.2, linestyle=":", label="Minimum cash (no credit used)")
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xticks(x, [lab.split(" ", 1)[1] for lab in base.labels], rotation=0)
    ax.set_xlabel("Week starting", color=INK2, fontsize=9)
    ax.set_ylabel("Net cash position (cash - credit line)", color=INK2, fontsize=9)
    ax.set_title("Saltmeadow Joinery Co. (fictional) - 13-week cash runway", loc="left", color=INK, fontsize=12, pad=20)
    ax.text(0, 1.015, f"{mc.n_sims:,} simulations of customer payment timing; synthetic data", transform=ax.transAxes,
            fontsize=8, color=INK2)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def receipts_vs_disbursements(path: str | Path, fr: ForecastResult) -> Path:
    x = np.arange(1, len(fr.labels) + 1)
    rec = fr.total_receipts
    dis = fr.total_disbursements + fr.rf["interest"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), dpi=130, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    wdt = 0.38
    ax.bar(x - wdt / 2 - 0.01, rec, wdt, color=BLUE, label="Receipts")
    ax.bar(x + wdt / 2 + 0.01, dis, wdt, color=ORANGE, label="Disbursements")
    ax.set_title(f"Weekly receipts vs disbursements - {fr.scenario.name} scenario (synthetic data)", loc="left",
                 color=INK, fontsize=12)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    ax2.plot(x, fr.rf["closing"], color=BLUE, linewidth=2, marker="o", markersize=4, label="Closing cash")
    ax2.plot(x, fr.rf["drawn_close"], color=AQUA, linewidth=2, marker="s", markersize=4, label="Credit line balance")
    ax2.axhline(fr.min_cash, color=CRITICAL, linewidth=1.2, linestyle=":", label="Minimum cash")
    _style(ax2)
    ax2.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax2.set_xticks(x, [lab.split(" ", 1)[1] for lab in fr.labels])
    ax2.set_xlabel("Week starting", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def backtest_chart(path: str | Path, per_origin) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    x = np.arange(len(per_origin))
    wdt = 0.38
    ax.bar(x - wdt / 2 - 0.01, per_origin["mae_days_naive"], wdt, color=ORANGE, label="Naive: pays on due date")
    ax.bar(x + wdt / 2 + 0.01, per_origin["mae_days_model"], wdt, color=BLUE, label="Customer behaviour model")
    ax.set_xticks(x, [str(o) for o in per_origin["origin"]], rotation=30, fontsize=7)
    ax.set_ylabel("MAE of payment date (days)", color=INK2, fontsize=9)
    ax.set_title("Backtest: collection-date error by forecast origin", loc="left", color=INK, fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
