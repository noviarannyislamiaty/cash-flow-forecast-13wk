import numpy as np
import pytest
from openpyxl import load_workbook

from cashflow import charts
from cashflow.behaviour import backtest, default_origins
from cashflow.excel import write_workbook
from cashflow.scenarios import monte_carlo, run_scenarios, standard_scenarios

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def bundle(inputs, model):
    res = run_scenarios(inputs, model, standard_scenarios(inputs))
    mc = monte_carlo(inputs, model, n_sims=200, seed=1)
    bt = backtest(inputs.ar_paid_history, default_origins(inputs.bank.as_of))
    return res, mc, bt


@pytest.fixture(scope="module")
def workbook(bundle, tmp_path_factory):
    res, mc, bt = bundle
    p = tmp_path_factory.mktemp("xl") / "f.xlsx"
    write_workbook(p, res, mc, bt.per_origin, bt.summary)
    return load_workbook(p), res


def _row(ws, label):
    for r in range(1, ws.max_row + 1):
        if ws.cell(row=r, column=1).value == label:
            return r
    raise KeyError(label)


def test_sheets_present(workbook):
    wb, _ = workbook
    for name in ("13-Week Forecast", "Scenarios", "Monte Carlo", "AR Collections", "AP Schedule", "Backtest",
                 "Forecast - Downside", "Forecast - Upside"):
        assert name in wb.sheetnames


def test_totals_and_closing_are_formulas(workbook):
    ws = workbook[0]["13-Week Forecast"]
    assert ws.cell(row=_row(ws, "Total receipts"), column=2).value.startswith("=SUM(")
    assert ws.cell(row=_row(ws, "Total disbursements"), column=2).value.startswith("=SUM(")
    closing = ws.cell(row=_row(ws, "Closing cash"), column=3).value
    op = _row(ws, "Opening cash")
    assert closing.startswith("=C") and f"C{op}" in closing
    # next week's opening links to previous closing
    assert ws.cell(row=op, column=3).value == f"=B{_row(ws, 'Closing cash')}"


def test_excel_line_items_sum_to_python_totals(workbook):
    ws, res = workbook[0]["13-Week Forecast"], workbook[1]
    base = res["Base"]
    tr, td = _row(ws, "Total receipts"), _row(ws, "Total disbursements")
    rec = [sum(ws.cell(row=r, column=j).value for r in range(_row(ws, "RECEIPTS") + 1, tr)) for j in range(2, 15)]
    dis = [sum(ws.cell(row=r, column=j).value for r in range(_row(ws, "DISBURSEMENTS") + 1, td)) for j in range(2, 15)]
    assert np.allclose(rec, base.total_receipts, atol=0.05)
    assert np.allclose(dis, base.total_disbursements + base.rf["interest"], atol=0.05)


def test_excel_recomputed_closing_matches_engine(workbook):
    """Evaluate the sheet's closing-cash logic in Python from the stored values."""
    ws, res = workbook[0]["13-Week Forecast"], workbook[1]
    base = res["Base"]
    tr, td = _row(ws, "Total receipts"), _row(ws, "Total disbursements")
    opening = ws.cell(row=_row(ws, "Opening cash"), column=2).value
    for j in range(2, 15):
        rec = sum(ws.cell(row=r, column=j).value for r in range(_row(ws, "RECEIPTS") + 1, tr))
        dis = sum(ws.cell(row=r, column=j).value for r in range(_row(ws, "DISBURSEMENTS") + 1, td))
        close = opening + rec - dis + ws.cell(row=_row(ws, "Credit line draw"), column=j).value \
            + ws.cell(row=_row(ws, "Credit line repayment"), column=j).value
        assert close == pytest.approx(base.rf["closing"][j - 2], abs=0.2)
        opening = close


def test_alert_row_and_number_format(workbook):
    ws = workbook[0]["13-Week Forecast"]
    alerts = [ws.cell(row=_row(ws, "Alert"), column=j).value for j in range(2, 15)]
    assert alerts == workbook[1]["Base"].flags
    assert "#,##0" in ws.cell(row=_row(ws, "Closing cash"), column=2).number_format


def test_scenario_sheet_values(workbook):
    ws, res = workbook[0]["Scenarios"], workbook[1]
    names = [ws.cell(row=r, column=1).value for r in range(4, 7)]
    assert names == ["Base", "Downside", "Upside"]
    assert ws.cell(row=5, column=14).value == pytest.approx(round(res["Downside"].rf["closing"][-1], 2))
    assert ws.cell(row=4, column=15).value.startswith("=MIN(")


def test_monte_carlo_sheet(workbook, bundle):
    ws = workbook[0]["Monte Carlo"]
    mc = bundle[1]
    assert ws.cell(row=3, column=2).value == "Net position P10"
    assert ws.cell(row=4, column=3).value == pytest.approx(round(mc.bands()["P50"].iloc[0], 2))


def test_charts_written(bundle, tmp_path):
    res, mc, bt = bundle
    files = [
        charts.fan_chart(tmp_path / "fan.png", res["Base"], mc, res),
        charts.receipts_vs_disbursements(tmp_path / "rvd.png", res["Base"]),
        charts.backtest_chart(tmp_path / "bt.png", bt.per_origin),
    ]
    for f in files:
        data = f.read_bytes()
        assert data[:8] == PNG_MAGIC and len(data) > 10_000
