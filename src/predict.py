"""Validate customer records and predict churn with the saved model.

Usage (from the project folder):
    python -m src.predict examples/customer_high_risk.json
    python -m src.predict examples/customers_batch.csv            # bad rows are reported, not fatal
    python -m src.predict examples/customers_batch.csv --out predictions.csv
"""
import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.data import CATEGORICAL_FEATURES, FEATURES, ID_COLUMN, INTERNET_ADDONS, TARGET
from src.train import MODEL_PATH

YES_NO = {"yes": "Yes", "no": "No", "true": "Yes", "false": "No", "1": "Yes", "0": "No"}


class InvalidCustomer(ValueError):
    """Raised when a record cannot be scored; .problems lists every reason."""

    def __init__(self, problems):
        self.problems = problems
        super().__init__("; ".join(problems))


def load_model(path: Path = MODEL_PATH, train_if_missing: bool = True) -> dict:
    if not Path(path).exists():
        if not train_if_missing:
            raise FileNotFoundError(f"No model at {path}. Run: python -m src.train")
        from src.train import train
        print("No saved model found, training one now (a few seconds)...", file=sys.stderr)
        return train(model_path=Path(path), verbose=False)
    return joblib.load(path)


def _number(value, name, problems):
    if value is None or (isinstance(value, str) and value.strip() == "") or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        x = float(str(value).strip())
    except ValueError:
        problems.append(f"{name} must be a number, got {value!r}")
        return None
    if math.isnan(x) or math.isinf(x):
        problems.append(f"{name} must be a finite number, got {value!r}")
        return None
    return x


def validate_customer(record: dict, bundle: dict) -> tuple[dict, list]:
    """Return (clean_record, warnings). Raises InvalidCustomer listing every problem found."""
    problems, warnings = [], []
    record = {k: v for k, v in record.items() if k not in (ID_COLUMN, TARGET)}

    missing = [f for f in FEATURES if f not in record or (f != "TotalCharges" and _blank(record[f]))]
    if missing:
        problems.append("missing field(s): " + ", ".join(missing))
    unknown = [k for k in record if k not in FEATURES]
    if unknown:
        warnings.append("ignored unknown field(s): " + ", ".join(unknown))

    clean = {}
    for col in CATEGORICAL_FEATURES:
        if col in missing:
            continue
        raw = str(record[col]).strip()
        if col == "SeniorCitizen":
            norm = YES_NO.get(raw.lower())
            value = {"Yes": "1", "No": "0"}.get(norm, raw)
            if value not in ("0", "1"):
                problems.append(f"SeniorCitizen must be 0/1 or Yes/No, got {record[col]!r}")
                continue
            clean[col] = int(value)
            continue
        allowed = bundle["categories"][col]
        match = next((a for a in allowed if a.lower() == raw.lower()), None)
        if match is None:
            problems.append(f"{col}={record[col]!r} is not one of {allowed}")
        else:
            clean[col] = match

    tenure = _number(record.get("tenure"), "tenure", problems) if "tenure" not in missing else None
    monthly = _number(record.get("MonthlyCharges"), "MonthlyCharges", problems) if "MonthlyCharges" not in missing else None
    total = _number(record.get("TotalCharges"), "TotalCharges", problems)

    if tenure is not None:
        if tenure < 0 or tenure != int(tenure):
            problems.append(f"tenure must be a whole number of months >= 0, got {record['tenure']!r}")
        lo, hi = bundle["ranges"]["tenure"]
        if tenure > hi:
            warnings.append(f"tenure {tenure:g} is above anything seen in training (max {hi:g}); prediction is an extrapolation")
    if monthly is not None:
        if monthly <= 0:
            problems.append(f"MonthlyCharges must be positive, got {record['MonthlyCharges']!r}")
        lo, hi = bundle["ranges"]["MonthlyCharges"]
        if monthly > 0 and not (lo <= monthly <= hi):
            warnings.append(f"MonthlyCharges {monthly:g} is outside the training range {lo:g}-{hi:g}")
    if total is not None and total < 0:
        problems.append(f"TotalCharges cannot be negative, got {record['TotalCharges']!r}")
    if total is None and "TotalCharges" not in [p.split()[0] for p in problems]:
        warnings.append("TotalCharges is blank; the training median will be used")
    if None not in (tenure, monthly, total) and tenure and monthly > 0 and total > (tenure + 1) * monthly * 1.5:
        warnings.append("TotalCharges is much larger than tenure x MonthlyCharges; please check the values")

    # Service consistency: add-ons need internet, MultipleLines needs phone service.
    if clean.get("InternetService") == "No":
        bad = [c for c in INTERNET_ADDONS if clean.get(c) not in (None, "No internet service")]
        if bad:
            problems.append("InternetService is 'No', so these must be 'No internet service': " + ", ".join(bad))
    elif clean.get("InternetService"):
        bad = [c for c in INTERNET_ADDONS if clean.get(c) == "No internet service"]
        if bad:
            problems.append("customer has internet, so these cannot be 'No internet service': " + ", ".join(bad))
    if clean.get("PhoneService") == "No" and clean.get("MultipleLines") not in (None, "No phone service"):
        problems.append("PhoneService is 'No', so MultipleLines must be 'No phone service'")
    if clean.get("PhoneService") == "Yes" and clean.get("MultipleLines") == "No phone service":
        problems.append("PhoneService is 'Yes', so MultipleLines cannot be 'No phone service'")

    if problems:
        raise InvalidCustomer(problems)
    clean.update({"tenure": int(tenure), "MonthlyCharges": monthly, "TotalCharges": total})
    return {f: clean[f] for f in FEATURES}, warnings


def _blank(v):
    return v is None or (isinstance(v, str) and v.strip() == "") or (isinstance(v, float) and math.isnan(v))


def predict_records(records: list[dict], bundle: dict) -> pd.DataFrame:
    """Score many records. Invalid rows get status 'error' and the reason; they never stop the batch."""
    rows, valid, idx = [], [], []
    for i, rec in enumerate(records):
        try:
            clean, warns = validate_customer(rec, bundle)
            valid.append(clean); idx.append(i)
            rows.append({"row": i + 1, "status": "ok", "message": "; ".join(warns)})
        except InvalidCustomer as e:
            rows.append({"row": i + 1, "status": "error", "message": str(e)})
    out = pd.DataFrame(rows)
    out["churn_probability"] = float("nan")
    out["prediction"] = ""
    if valid:
        proba = bundle["pipeline"].predict_proba(pd.DataFrame(valid, columns=FEATURES))[:, 1]
        out.loc[idx, "churn_probability"] = proba.round(4)
        out.loc[idx, "prediction"] = ["Likely to churn" if p >= bundle["threshold"] else "Likely to stay" for p in proba]
    ids = [r.get(ID_COLUMN, "") for r in records]
    if any(ids):
        out.insert(1, ID_COLUMN, ids)
    return out


def read_records(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else [data]
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    raise ValueError("Input must be a .json or .csv file")


def main():
    p = argparse.ArgumentParser(description="Predict churn for customers in a JSON or CSV file.")
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, help="optional CSV file to write the predictions to")
    a = p.parse_args()
    bundle = load_model()
    result = predict_records(read_records(a.input), bundle)
    pd.set_option("display.max_colwidth", 90, "display.width", 200)
    print(f"Decision threshold: {bundle['threshold']:.3f} (probability at or above it = 'Likely to churn')\n")
    print(result.to_string(index=False))
    if a.out:
        result.to_csv(a.out, index=False)
        print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
