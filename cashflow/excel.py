"""Formatted Excel workbook output (openpyxl)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .forecast import ForecastResult
from .scenarios import MonteCarloResult

MONEY = '#,##0;[Red](#,##0);"-"'
HEAD_FILL = PatternFill("solid", fgColor="1F3A5F")
SECTION_FILL = PatternFill("solid", fgColor="E8EEF5")
ALERT_FILL = PatternFill("solid", fgColor="F8D7DA")
WHITE_BOLD = Font(bold=True, color="FFFFFF")
BOLD = Font(bold=True)
THIN_TOP = Border(top=Side(style="thin", color="666666"))


def _header(ws, row: int, labels: list[str], first: str = "") -> None:
    ws.cell(row=row, column=1, value=first)
    for j, lab in enumerate(labels, start=2):
        ws.cell(row=row, column=j, value=lab)
    ws.cell(row=row, column=len(labels) + 2, value="13-wk total")
    for j in range(1, len(labels) + 3):
        c = ws.cell(row=row, column=j)
        c.fill = HEAD_FILL
        c.font = WHITE_BOLD
        c.alignment = Alignment(horizontal="center", wrap_text=True)


def write_forecast_sheet(ws, fr: ForecastResult, title: str) -> dict[str, int]:
    """Write the 13-week table. Totals, net flow, closing and next opening are
    live Excel formulas; line items are values. Returns row numbers by role."""
    W = len(fr.labels)
    last_col = get_column_letter(W + 1)
    tot_col = W + 2
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = (f"Fictional client: Saltmeadow Joinery Co. | As of {fr.as_of:%Y-%m-%d} | "
                f"Scenario: {fr.scenario.name} | AP policy: {fr.scenario.ap_policy} | Synthetic data - not financial advice")
    ws["A2"].font = Font(italic=True, color="666666")
    _header(ws, 4, fr.labels, "Line item")
    rows: dict[str, int] = {}
    r = 5
    rows["opening"] = r
    ws.cell(row=r, column=1, value="Opening cash").font = BOLD
    r += 1
    ws.cell(row=r, column=1, value="RECEIPTS").fill = SECTION_FILL
    r += 1
    rec_start = r
    for k, v in fr.receipts.items():
        ws.cell(row=r, column=1, value=f"  {k}")
        for j, x in enumerate(v, start=2):
            ws.cell(row=r, column=j, value=round(float(x), 2))
        r += 1
    rec_end = r - 1
    rows["total_receipts"] = r
    ws.cell(row=r, column=1, value="Total receipts").font = BOLD
    for j in range(2, W + 2):
        col = get_column_letter(j)
        ws.cell(row=r, column=j, value=f"=SUM({col}{rec_start}:{col}{rec_end})").font = BOLD
    r += 1
    ws.cell(row=r, column=1, value="DISBURSEMENTS").fill = SECTION_FILL
    r += 1
    dis_start = r
    items = list(fr.disbursements.items()) + [("Credit line interest", fr.rf["interest"])]
    for k, v in items:
        ws.cell(row=r, column=1, value=f"  {k}")
        for j, x in enumerate(v, start=2):
            ws.cell(row=r, column=j, value=round(float(x), 2))
        r += 1
    dis_end = r - 1
    rows["total_disbursements"] = r
    ws.cell(row=r, column=1, value="Total disbursements").font = BOLD
    for j in range(2, W + 2):
        col = get_column_letter(j)
        ws.cell(row=r, column=j, value=f"=SUM({col}{dis_start}:{col}{dis_end})").font = BOLD
    r += 1
    rows["net"] = r
    ws.cell(row=r, column=1, value="Net cash flow (pre-financing)").font = BOLD
    for j in range(2, W + 2):
        col = get_column_letter(j)
        ws.cell(row=r, column=j, value=f"={col}{rows['total_receipts']}-{col}{rows['total_disbursements']}")
    r += 1
    rows["draw"] = r
    ws.cell(row=r, column=1, value="Credit line draw")
    for j, x in enumerate(fr.rf["draw"], start=2):
        ws.cell(row=r, column=j, value=round(float(x), 2))
    r += 1
    rows["repay"] = r
    ws.cell(row=r, column=1, value="Credit line repayment")
    for j, x in enumerate(fr.rf["repay"], start=2):
        ws.cell(row=r, column=j, value=-round(float(x), 2))
    r += 1
    rows["closing"] = r
    ws.cell(row=r, column=1, value="Closing cash").font = BOLD
    for j in range(2, W + 2):
        col = get_column_letter(j)
        c = ws.cell(row=r, column=j,
                    value=f"={col}{rows['opening']}+{col}{rows['net']}+{col}{rows['draw']}+{col}{rows['repay']}")
        c.font = BOLD
        c.border = THIN_TOP
    # opening: first week value, later weeks = previous closing
    ws.cell(row=rows["opening"], column=2, value=round(float(fr.rf["opening"][0]), 2))
    for j in range(3, W + 2):
        ws.cell(row=rows["opening"], column=j, value=f"={get_column_letter(j - 1)}{rows['closing']}")
    r += 1
    rows["balance"] = r
    ws.cell(row=r, column=1, value="Credit line balance (end of week)")
    for j, x in enumerate(fr.rf["drawn_close"], start=2):
        ws.cell(row=r, column=j, value=round(float(x), 2))
    r += 1
    rows["min_cash"] = r
    ws.cell(row=r, column=1, value="Minimum cash threshold")
    for j in range(2, W + 2):
        ws.cell(row=r, column=j, value=fr.min_cash)
    r += 1
    rows["alerts"] = r
    ws.cell(row=r, column=1, value="Alert")
    for j, f in enumerate(fr.flags, start=2):
        c = ws.cell(row=r, column=j, value=f)
        c.alignment = Alignment(wrap_text=True)
        if f != "OK":
            c.fill = ALERT_FILL
    # 13-week totals for flow rows
    for key in ("total_receipts", "total_disbursements", "net", "draw", "repay"):
        rr = rows[key]
        ws.cell(row=rr, column=tot_col, value=f"=SUM(B{rr}:{last_col}{rr})").font = BOLD
    for rr in list(range(rec_start, rec_end + 1)) + list(range(dis_start, dis_end + 1)):
        ws.cell(row=rr, column=tot_col, value=f"=SUM(B{rr}:{last_col}{rr})")
    for row in ws.iter_rows(min_row=5, max_row=rows["min_cash"], min_col=2, max_col=tot_col):
        for c in row:
            c.number_format = MONEY
    ws.conditional_formatting.add(
        f"B{rows['closing']}:{last_col}{rows['closing']}",
        CellIsRule(operator="lessThan", formula=[f"B{rows['min_cash']}"], fill=ALERT_FILL),
    )
    ws.column_dimensions["A"].width = 34
    for j in range(2, tot_col + 1):
        ws.column_dimensions[get_column_letter(j)].width = 12.5
    ws.freeze_panes = "B5"
    return rows


def _df_sheet(ws, df: pd.DataFrame, title: str, money_cols: list[str] | None = None) -> None:
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=13)
    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(row=3, column=j, value=str(col))
        c.fill = HEAD_FILL
        c.font = WHITE_BOLD
        ws.column_dimensions[get_column_letter(j)].width = max(12, min(40, len(str(col)) + 4))
    for i, rec in enumerate(df.itertuples(index=False), start=4):
        for j, v in enumerate(rec, start=1):
            if isinstance(v, pd.Timestamp):
                v = v.date()
            elif hasattr(v, "item"):
                v = v.item()
            c = ws.cell(row=i, column=j, value=v)
            if money_cols and df.columns[j - 1] in money_cols:
                c.number_format = MONEY


def write_workbook(path: str | Path, results: dict[str, ForecastResult], mc: MonteCarloResult | None = None,
                   backtest_df: pd.DataFrame | None = None, backtest_summary: dict | None = None) -> Path:
    path = Path(path)
    wb = Workbook()
    base = results.get("Base") or next(iter(results.values()))
    ws = wb.active
    ws.title = "13-Week Forecast"
    write_forecast_sheet(ws, base, "13-Week Direct Cash Flow Forecast")

    # Scenario comparison
    ws2 = wb.create_sheet("Scenarios")
    ws2["A1"] = "Scenario comparison - closing cash and credit line balance by week"
    ws2["A1"].font = Font(bold=True, size=13)
    _header(ws2, 3, base.labels, "Closing cash")
    ws2.cell(row=3, column=len(base.labels) + 2, value="Lowest")
    r = 4
    for name, fr in results.items():
        ws2.cell(row=r, column=1, value=name)
        for j, x in enumerate(fr.rf["closing"], start=2):
            ws2.cell(row=r, column=j, value=round(float(x), 2)).number_format = MONEY
        L = get_column_letter(len(fr.labels) + 1)
        ws2.cell(row=r, column=len(fr.labels) + 2, value=f"=MIN(B{r}:{L}{r})").number_format = MONEY
        r += 1
    r += 1
    _header(ws2, r, base.labels, "Credit line balance")
    ws2.cell(row=r, column=len(base.labels) + 2, value="Peak")
    r += 1
    for name, fr in results.items():
        ws2.cell(row=r, column=1, value=name)
        for j, x in enumerate(fr.rf["drawn_close"], start=2):
            ws2.cell(row=r, column=j, value=round(float(x), 2)).number_format = MONEY
        L = get_column_letter(len(fr.labels) + 1)
        ws2.cell(row=r, column=len(fr.labels) + 2, value=f"=MAX(B{r}:{L}{r})").number_format = MONEY
        r += 1
    r += 1
    ws2.cell(row=r, column=1, value="Scenario definitions").font = BOLD
    r += 1
    for name, fr in results.items():
        s = fr.scenario
        ws2.cell(row=r, column=1, value=name)
        ws2.cell(row=r, column=2, value=(f"customer delays={s.customer_delay_days or 'none'}; all collections shift="
                                         f"{s.all_delay_days}d; pipeline x{s.pipeline_scale}; "
                                         f"prob x{s.pipeline_prob_scale}; AP policy={s.ap_policy}"))
        r += 1
    ws2.column_dimensions["A"].width = 22
    for name, fr in results.items():
        sws = wb.create_sheet(f"Forecast - {name}"[:31])
        write_forecast_sheet(sws, fr, f"13-Week Forecast - {name} scenario")

    if mc is not None:
        ws3 = wb.create_sheet("Monte Carlo")
        net = mc.bands("net_position")
        clo = mc.bands("closing")
        df = pd.DataFrame({
            "Week": base.labels,
            "Net position P10": net["P10"].round(2), "Net position P50": net["P50"].round(2),
            "Net position P90": net["P90"].round(2),
            "Closing cash P10": clo["P10"].round(2), "Closing cash P50": clo["P50"].round(2),
            "Closing cash P90": clo["P90"].round(2),
            "P(credit draw)": mc.draw_prob.round(4), "P(below min cash)": mc.breach_prob.round(4),
        })
        _df_sheet(ws3, df, f"Monte Carlo collection timing ({mc.n_sims} simulations). Net position = cash - credit balance",
                  money_cols=[c for c in df.columns if "P1" in c or "P5" in c or "P9" in c])

    ar = base.ar_pred[["invoice_id", "customer_id", "invoice_date", "due_date", "amount", "naive_paid_date",
                       "pred_paid_date"]].copy()
    _df_sheet(wb.create_sheet("AR Collections"), ar, "Open AR: naive due-date vs behaviour-model collection date",
              money_cols=["amount"])
    aps = base.ap_schedule[["bill_id", "vendor", "category", "due_date", "amount", "pay_date", "pay_amount",
                            "discount_taken", "discount_saving"]]
    _df_sheet(wb.create_sheet("AP Schedule"), aps, f"AP payment schedule (policy: {base.scenario.ap_policy})",
              money_cols=["amount", "pay_amount", "discount_saving"])
    if backtest_df is not None:
        wsb = wb.create_sheet("Backtest")
        _df_sheet(wsb, backtest_df.round(2), "Rolling-origin backtest: behaviour model vs naive due-date",
                  money_cols=["open_amount", "weekly_mae_model", "weekly_mae_naive"])
        if backtest_summary:
            r = len(backtest_df) + 6
            for k, v in backtest_summary.items():
                wsb.cell(row=r, column=1, value=k)
                wsb.cell(row=r, column=2, value=round(float(v), 2))
                r += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
