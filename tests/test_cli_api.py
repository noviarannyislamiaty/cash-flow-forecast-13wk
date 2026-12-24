import json

import pytest
from fastapi.testclient import TestClient

from cashflow.api import app
from cashflow.cli import _parse_delays, main
from tests.conftest import DATA

client = TestClient(app)


def test_cli_backtest(capsys):
    assert main(["backtest", "--data", str(DATA)]) == 0
    out = capsys.readouterr().out
    assert "mae_days_model" in out


def test_cli_scenario(capsys):
    assert main(["scenario", "--data", str(DATA), "--delay", "C05=21", "--pipeline-scale", "0.8"]) == 0
    out = capsys.readouterr().out
    assert "Closing cash" in out and '"scenario": "Custom"' in out


def test_cli_run_writes_outputs(tmp_path, capsys):
    out = tmp_path / "o"
    assert main(["run", "--data", str(DATA), "--out", str(out), "--sims", "200", "--no-charts"]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert set(s["scenarios"]) == {"Base", "Downside", "Upside"}
    assert (out / "cash_flow_forecast_13wk.xlsx").exists()
    assert (out / "forecast_base.csv").exists()
    assert not (out / "cash_runway_fan_chart.png").exists()


def test_cli_run_with_charts(tmp_path, capsys):
    out = tmp_path / "o"
    main(["run", "--data", str(DATA), "--out", str(out), "--sims", "100"])
    assert (out / "cash_runway_fan_chart.png").stat().st_size > 10_000
    assert (out / "receipts_vs_disbursements.png").exists()


def test_cli_generate_data(tmp_path, capsys):
    assert main(["generate-data", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "ar_open.csv").exists()


def test_parse_delays():
    assert _parse_delays(["C01=7", "C02=-3"]) == {"C01": 7, "C02": -3}


def test_api_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_api_forecast_default():
    r = client.post("/forecast", json={})
    assert r.status_code == 200
    body = r.json()
    assert len(body["weeks"]) == 13
    w0 = body["weeks"][0]
    total_r = sum(w0["receipts"].values())
    total_d = sum(w0["disbursements"].values())
    assert w0["opening"] + total_r - total_d + w0["draw"] - w0["repay"] == pytest.approx(w0["closing"], abs=0.05)
    for a, b in zip(body["weeks"], body["weeks"][1:]):
        assert b["opening"] == pytest.approx(a["closing"], abs=0.01)


def test_api_downside_lowers_receipts():
    base = client.post("/forecast", json={}).json()["summary"]
    down = client.post("/forecast", json={"customer_delay_days": {"C05": 21}, "pipeline_scale": 0.8}).json()["summary"]
    assert down["total_receipts"] < base["total_receipts"]


def test_api_monte_carlo():
    body = client.post("/forecast", json={"monte_carlo_sims": 200, "seed": 3}).json()
    assert set(body["monte_carlo"]) == {"P10", "P50", "P90"}
    assert all(a <= b for a, b in zip(body["monte_carlo"]["P10"], body["monte_carlo"]["P90"]))


def test_api_rejects_unknown_customer():
    assert client.post("/forecast", json={"customer_delay_days": {"NOPE": 5}}).status_code == 422


def test_api_rejects_bad_policy():
    assert client.post("/forecast", json={"ap_policy": "never"}).status_code == 422


def test_api_rejects_out_of_range():
    assert client.post("/forecast", json={"pipeline_scale": -1}).status_code == 422
    assert client.post("/forecast", json={"monte_carlo_sims": 10**6}).status_code == 422


def test_api_respects_data_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CASHFLOW_DATA_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        client.post("/forecast", json={})
