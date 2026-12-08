"""Tests for input validation and prediction. Run with:  python -m pytest -q"""
import json
from pathlib import Path

import pytest

from src.predict import InvalidCustomer, load_model, predict_records, read_records, validate_customer

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def bundle():
    return load_model()  # trains a model first if models/churn_model.joblib does not exist


@pytest.fixture
def customer():
    return json.loads((ROOT / "examples" / "customer_high_risk.json").read_text())


def test_valid_customer_gets_probability(bundle, customer):
    out = predict_records([customer], bundle)
    assert out.loc[0, "status"] == "ok"
    assert 0.0 <= out.loc[0, "churn_probability"] <= 1.0


def test_high_risk_scores_above_low_risk(bundle, customer):
    low = json.loads((ROOT / "examples" / "customer_low_risk.json").read_text())
    out = predict_records([customer, low], bundle)
    assert out.loc[0, "churn_probability"] > out.loc[1, "churn_probability"]


def test_missing_field_is_rejected(bundle, customer):
    del customer["Contract"]
    with pytest.raises(InvalidCustomer, match="missing field"):
        validate_customer(customer, bundle)


@pytest.mark.parametrize("field,value,message", [
    ("Contract", "Weekly", "is not one of"),
    ("tenure", -3, "whole number of months"),
    ("tenure", 2.5, "whole number of months"),
    ("MonthlyCharges", "seventy", "must be a number"),
    ("MonthlyCharges", 0, "must be positive"),
    ("TotalCharges", -10, "cannot be negative"),
    ("SeniorCitizen", "maybe", "SeniorCitizen must be"),
])
def test_bad_values_are_rejected(bundle, customer, field, value, message):
    customer[field] = value
    with pytest.raises(InvalidCustomer, match=message):
        validate_customer(customer, bundle)


def test_inconsistent_services_are_rejected(bundle, customer):
    customer["InternetService"] = "No"          # but add-ons still say Yes/No
    with pytest.raises(InvalidCustomer, match="No internet service"):
        validate_customer(customer, bundle)


def test_new_customer_with_blank_total_is_accepted_with_warning(bundle, customer):
    customer.update(tenure=0, TotalCharges="")
    clean, warnings = validate_customer(customer, bundle)
    assert clean["TotalCharges"] is None
    assert any("blank" in w for w in warnings)


def test_case_and_whitespace_are_normalised(bundle, customer):
    customer.update(Contract="  month-to-MONTH ", gender="female", SeniorCitizen="Yes", tenure="2")
    clean, _ = validate_customer(customer, bundle)
    assert clean["Contract"] == "Month-to-month" and clean["gender"] == "Female"
    assert clean["SeniorCitizen"] == 1 and clean["tenure"] == 2


def test_out_of_range_value_warns_but_scores(bundle, customer):
    customer["MonthlyCharges"] = 300
    _, warnings = validate_customer(customer, bundle)
    assert any("outside the training range" in w for w in warnings)


def test_batch_keeps_going_past_bad_rows(bundle):
    out = predict_records(read_records(ROOT / "examples" / "customers_batch.csv"), bundle)
    assert len(out) == 11
    assert (out["status"] == "error").sum() == 4
    assert out.loc[out["status"] == "ok", "churn_probability"].between(0, 1).all()
