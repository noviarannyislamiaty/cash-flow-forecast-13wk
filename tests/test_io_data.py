import filecmp
import shutil

import pandas as pd
import pytest

from cashflow.data_gen import AS_OF, generate
from cashflow.io import DataValidationError, load_inputs, validate
from tests.conftest import DATA


def test_committed_data_loads(inputs):
    assert inputs.bank.as_of == AS_OF
    assert inputs.bank.as_of.dayofweek == 0  # Monday
    assert len(inputs.ar_open) > 0 and len(inputs.ar_paid_history) > 100


def test_generator_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a)
    generate(b)
    for f in a.glob("*.csv"):
        assert filecmp.cmp(f, b / f.name, shallow=False)


def test_committed_data_matches_generator(tmp_path):
    generate(tmp_path)
    for f in tmp_path.glob("*.csv"):
        assert filecmp.cmp(f, DATA / f.name, shallow=False), f.name


def test_open_and_paid_are_disjoint(inputs):
    assert set(inputs.ar_open["invoice_id"]).isdisjoint(inputs.ar_paid_history["invoice_id"])
    assert (inputs.ar_paid_history["paid_date"] < inputs.bank.as_of).all()
    assert (inputs.ar_open["invoice_date"] < inputs.bank.as_of).all()


def test_client_and_counterparties_marked_fictional(inputs):
    assert inputs.customers["name"].str.contains("fictional").all()
    assert inputs.ap_open["vendor"].str.contains("fictional").all()


def test_missing_column_raises():
    df = pd.DataFrame({"invoice_id": ["a"]})
    with pytest.raises(DataValidationError):
        validate("ar_open", df)


def test_negative_amount_raises(inputs):
    df = inputs.ar_open.copy()
    df.loc[df.index[0], "amount"] = -5
    with pytest.raises(DataValidationError):
        validate("ar_open", df)


def test_rule_violations_raise(inputs):
    pipe = inputs.pipeline.copy()
    pipe.loc[pipe.index[0], "probability"] = 1.5
    dup = pd.concat([inputs.ap_open, inputs.ap_open.iloc[[0]]])
    ar = inputs.ar_open.copy()
    ar.loc[ar.index[0], "due_date"] = ar.loc[ar.index[0], "invoice_date"] - pd.Timedelta(days=1)
    for name, df in (("pipeline", pipe), ("ap_open", dup), ("ar_open", ar)):
        with pytest.raises(DataValidationError):
            validate(name, df)


def test_bad_date_raises(inputs):
    df = inputs.payroll.copy().astype({"pay_date": "object"})
    df.loc[df.index[0], "pay_date"] = "not-a-date"
    with pytest.raises(DataValidationError):
        validate("payroll", df)


def test_unknown_customer_raises(tmp_path):
    shutil.copytree(DATA, tmp_path / "d")
    p = tmp_path / "d" / "pipeline.csv"
    df = pd.read_csv(p)
    df.loc[0, "customer_id"] = "C99"
    df.to_csv(p, index=False)
    with pytest.raises(DataValidationError):
        load_inputs(tmp_path / "d")


def test_missing_file_raises(tmp_path):
    shutil.copytree(DATA, tmp_path / "d")
    (tmp_path / "d" / "bank.csv").unlink()
    with pytest.raises(FileNotFoundError):
        load_inputs(tmp_path / "d")
