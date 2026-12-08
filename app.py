"""Customer churn demo (Streamlit).

Run from the project folder:
    streamlit run app.py

Tabs
- Single customer: fill in a customer, get a churn probability, the decision and the main reasons (SHAP).
- Batch CSV: upload many customers; rows with bad values are listed with the reason instead of crashing.
- Model card: test-set results, threshold and what the model should and should not be used for.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from src.data import CATEGORICAL_FEATURES, FEATURES, INTERNET_ADDONS
from src.predict import InvalidCustomer, load_model, predict_records, validate_customer

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource(show_spinner="Loading model (training it first if needed)...")
def get_model():
    return load_model()


@st.cache_resource
def get_explainer(_bundle):
    try:
        import shap
        return shap.TreeExplainer(_bundle["pipeline"].named_steps["clf"])
    except Exception:  # SHAP is optional: the demo still predicts without it
        return None


def explain(bundle, row: pd.DataFrame, top: int = 6) -> pd.DataFrame | None:
    """SHAP contribution of each ORIGINAL column for one customer (one-hot columns summed back)."""
    explainer = get_explainer(bundle)
    if explainer is None:
        return None
    prep = bundle["pipeline"].named_steps["prep"]
    values = explainer.shap_values(prep.transform(row))[0]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]

    def origin(name):
        return next((c for c in CATEGORICAL_FEATURES if name.startswith(c + "_")), name)

    contrib = pd.Series(values, index=[origin(n) for n in names]).groupby(level=0).sum()
    contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top)
    return pd.DataFrame({"Feature": contrib.index, "Customer's value": [str(row.iloc[0][c]) for c in contrib.index],
                         "Effect on churn risk": ["raises" if v > 0 else "lowers" for v in contrib.values],
                         "Strength (log-odds)": contrib.values.round(3)})


bundle = get_model()
cats = bundle["categories"]
m = bundle["metrics"]["test_at_tuned_threshold"]

st.title("Telco Customer Churn Predictor")
st.caption(f"Tuned XGBoost trained on the IBM Telco Customer Churn data. Held-out test ROC-AUC {m['roc_auc']:.3f}. "
           "A decision-support tool: it estimates risk, it does not decide anything about a customer.")

tab1, tab2, tab3 = st.tabs(["Single customer", "Batch CSV", "Model card"])

with tab1:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Customer details")
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", cats["gender"])
        senior = c2.selectbox("Senior citizen", ["No", "Yes"])
        partner = c3.selectbox("Partner", cats["Partner"])
        dependents = c1.selectbox("Dependents", cats["Dependents"])
        tenure = c2.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
        contract = c3.selectbox("Contract", cats["Contract"])
        monthly = c1.number_input("Monthly charges", min_value=0.0, max_value=500.0, value=70.0, step=0.5)
        total_known = c2.checkbox("Total charges known", value=True,
                                  help="Untick for a brand-new customer with no bill yet; the model then uses the training median.")
        total = c3.number_input("Total charges", min_value=0.0, value=float(round(monthly * max(tenure, 1), 2)),
                                step=10.0, disabled=not total_known)
        paperless = c1.selectbox("Paperless billing", cats["PaperlessBilling"])
        payment = c2.selectbox("Payment method", cats["PaymentMethod"])

        st.markdown("**Services**")
        s1, s2, s3 = st.columns(3)
        phone = s1.selectbox("Phone service", cats["PhoneService"], index=cats["PhoneService"].index("Yes"))
        lines_opts = ["No phone service"] if phone == "No" else [o for o in cats["MultipleLines"] if o != "No phone service"]
        lines = s2.selectbox("Multiple lines", lines_opts)
        internet = s3.selectbox("Internet service", cats["InternetService"])
        addon_opts = ["No internet service"] if internet == "No" else ["No", "Yes"]
        addons = {}
        cols = st.columns(3)
        for i, col in enumerate(INTERNET_ADDONS):
            addons[col] = cols[i % 3].selectbox(col, addon_opts, key=col)

    record = {"gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
              "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
              "InternetService": internet, **addons, "Contract": contract, "PaperlessBilling": paperless,
              "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total if total_known else ""}

    with right:
        st.subheader("Prediction")
        threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(bundle["threshold"], 2)), 0.01,
                              help=f"Default {bundle['threshold']:.2f} = best F1 on cross-validated training predictions. "
                                   "Lower it to catch more churners (more false alarms); raise it for fewer, surer flags.")
        try:
            clean, warns = validate_customer(record, bundle)
            row = pd.DataFrame([clean], columns=FEATURES)
            p = float(bundle["pipeline"].predict_proba(row)[0, 1])
            flagged = p >= threshold
            st.metric("Estimated churn probability", f"{p:.0%}")
            st.progress(min(max(p, 0.0), 1.0))
            (st.error if flagged else st.success)(
                f"{'Likely to churn' if flagged else 'Likely to stay'} at threshold {threshold:.2f}")
            for w in warns:
                st.warning(w)
            reasons = explain(bundle, row)
            if reasons is not None:
                st.markdown("**Main reasons for this customer** (SHAP)")
                st.dataframe(reasons, hide_index=True)
                st.caption("These are associations learned from historical data, not causes.")
        except InvalidCustomer as e:
            st.error("This customer cannot be scored:")
            for prob in e.problems:
                st.write("- " + prob)

with tab2:
    st.subheader("Score a CSV of customers")
    st.write("Columns must match the dataset (customerID optional, Churn ignored). "
             "Try `examples/customers_batch.csv`, which includes some deliberately broken rows.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up, dtype=str, keep_default_na=False)
        except Exception as e:
            st.error(f"Could not read the file as CSV: {e}")
            df = None
        if df is not None:
            if df.empty:
                st.warning("The file has no rows.")
            else:
                res = predict_records(df.to_dict("records"), bundle)
                ok = res["status"].eq("ok")
                a, b, c = st.columns(3)
                a.metric("Rows", len(res)); b.metric("Scored", int(ok.sum())); c.metric("Rejected", int((~ok).sum()))
                st.dataframe(res, hide_index=True)
                st.download_button("Download predictions", res.to_csv(index=False), "predictions.csv", "text/csv")

with tab3:
    st.subheader("Model card")
    t5, tt = bundle["metrics"]["test_at_0.5"], bundle["metrics"]["test_at_tuned_threshold"]
    st.markdown(f"""
- **Model:** scikit-learn pipeline (median impute + scale numeric, one-hot categorical) followed by tuned XGBoost.
- **Data:** IBM Telco Customer Churn (Kaggle), {bundle['metrics']['rows']['train']} training and {bundle['metrics']['rows']['test']} test customers, stratified 80/20 split.
- **Test set (never used for training or tuning):** ROC-AUC {t5['roc_auc']:.3f}, PR-AUC {t5['pr_auc']:.3f}.
- **At threshold {tt['threshold']:.3f}:** recall {tt['recall']:.2f}, precision {tt['precision']:.2f}, F1 {tt['f1']:.2f}.
- **Intended use:** ranking customers for a *beneficial* retention offer, reviewed by a person.
- **Not for:** penalising customers, pricing decisions, or use on data from another company without re-checking.
- **Known issue:** senior citizens are flagged more often and have a higher false-positive rate (see the notebook, Stage 4, fairness check).
""")
    cm = tt["confusion_matrix"]
    st.table(pd.DataFrame([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                          index=["Actually stayed", "Actually churned"], columns=["Predicted stay", "Predicted churn"]))
    with st.expander("Hyper-parameters"):
        st.code(json.dumps(bundle["metrics"]["params"], indent=2))
