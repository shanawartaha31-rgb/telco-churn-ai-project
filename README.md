# Customer Churn Prediction (Telco)

Predicting which telecom customers are about to cancel their service, so a retention team can contact them first.
Artificial Intelligence group project, The University of Lahore, Fall 2026. **Category A: Machine Learning.**

**Group <No>:** Shanawar Taha, Taiba Saleem, Hassan Nawaz

---

## Results at a glance

Final model: **tuned XGBoost**, evaluated once on a held-out test set of 1,405 customers that was never used for training, tuning or choosing the threshold.

| Model | 5-fold CV ROC-AUC (train) | Test ROC-AUC | Test PR-AUC | Test F1 (churn) * |
|---|---|---|---|---|
| Majority-class baseline | 0.500 | 0.500 | 0.265 | 0.000 |
| Categorical Naive Bayes | 0.827 | 0.816 | 0.622 | 0.610 |
| Decision tree (depth 5) | 0.830 | 0.822 | 0.593 | 0.620 |
| Lasso logistic regression | 0.846 | 0.840 | 0.637 | 0.619 |
| Neural network (PyTorch MLP) | 0.846 | 0.841 | 0.640 | 0.602 |
| **XGBoost (tuned)** | **0.851** | **0.843** | **0.659** | **0.631** |

\* at each model's own threshold, chosen on cross-validated *training* predictions (the baseline always predicts "no churn"). For XGBoost that threshold is 0.34, giving recall 0.76 and precision 0.54 on the test set. Numbers come from the notebook; `python -m src.train` reproduces the XGBoost row to within 0.002 (it uses the tuned settings rounded to 4 digits).

The notebook explains why the models end up this close together, shows that XGBoost's lead over the baselines is bigger than fold-to-fold noise, and checks for unequal errors across gender and senior-citizen groups.

## Dataset

**IBM Telco Customer Churn**, published on Kaggle: <https://www.kaggle.com/datasets/blastchar/telco-customer-churn> (originally an IBM sample dataset).
7,043 customers, 19 input columns (demographics, account and billing details, subscribed services) and the target `Churn` (Yes/No, about 26.5% Yes).
A copy is included at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

Cleaning: `customerID` is dropped, `TotalCharges` is converted from text to a number (11 brand-new customers have it blank; these are filled with the training median inside the pipeline), duplicate rows are removed, leaving 7,021 rows.

## Project structure

```
├── app.py                        Streamlit demo (single customer, batch CSV, model card)
├── src/
│   ├── data.py                   loading and cleaning, column lists
│   ├── model.py                  preprocessing + tuned XGBoost pipeline
│   ├── train.py                  train, choose threshold, evaluate on the test set, save the model
│   └── predict.py                input validation and prediction (also a command-line tool)
├── tests/test_predict.py         15 tests, mostly for bad or unusual inputs
├── notebooks/churn_analysis.ipynb  the full analysis (Stages 1-4), with outputs
├── examples/                     sample customers, including a CSV with deliberately broken rows
├── data/                         the dataset
├── models/                       the trained model is written here (not committed)
├── requirements.txt              for the demo, training and tests
└── requirements-notebook.txt     extra packages for the notebook (PyTorch, LightGBM, Optuna, plotting)
```

## How to run

Run every command from the project folder. Python 3.10 or newer.

```bash
# 1. Create a virtual environment and install the packages
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Train the model (a few seconds). Prints the test-set results and saves models/churn_model.joblib
python -m src.train

# 3. Start the demo; it opens in the browser at http://localhost:8501
streamlit run app.py

# 4. Run the tests
python -m pytest -q
```

Predict from the command line instead of the app:

```bash
python -m src.predict examples/customer_high_risk.json
python -m src.predict examples/customers_batch.csv --out predictions.csv
```

Try different model settings (the saved model is replaced; run `python -m src.train` again to go back to the tuned one):

```bash
python -m src.train --max-depth 6 --n-estimators 600
python -m src.train --scale-pos-weight 3
```

Full analysis notebook (about 10-15 minutes, because of the hyper-parameter searches):

```bash
pip install -r requirements-notebook.txt
cd notebooks
jupyter notebook churn_analysis.ipynb
```

## The demo

- **Single customer:** enter a customer's details and get the churn probability, the decision at the chosen threshold and the six features that pushed this prediction up or down (SHAP values). The threshold slider shows the trade-off between catching more churners and raising more false alarms.
- **Batch CSV:** upload a file of customers. Every row is checked, rows with problems are listed with the reason, and the rest are scored. `examples/customers_batch.csv` contains 4 broken rows to show this.
- **Model card:** test-set metrics, confusion matrix, intended use and known limitations.

### Input checks (edge cases)

| Input | What happens |
|---|---|
| Missing column, or a category the model has never seen (e.g. `Contract = Weekly`) | Rejected with the list of allowed values |
| Negative, fractional or non-numeric `tenure`; `MonthlyCharges` of 0 or text; negative `TotalCharges` | Rejected with the reason |
| `InternetService = No` but an internet add-on set to Yes/No (or the phone equivalent) | Rejected as inconsistent |
| Blank `TotalCharges` (a new customer) | Accepted with a warning; the training median is used, as in training |
| Values outside the range seen in training (e.g. `MonthlyCharges = 300`) | Accepted with a warning that the prediction is an extrapolation |
| Different capitalisation or extra spaces (`month-to-MONTH`), `SeniorCitizen` as Yes/No | Normalised and accepted |
| One bad row in a batch file | Only that row is rejected; the others are still scored |

## Method in short

1. Stratified 80/20 train/test split (`random_state=42`); the test set is used once, at the end.
2. Preprocessing (median imputation and scaling for numbers, one-hot encoding for categories) sits inside a scikit-learn `Pipeline`, so it is re-fitted on the training part of every cross-validation fold and never sees validation or test data.
3. Models compared on the same stratified 5-fold cross-validation folds, selected by ROC-AUC. Accuracy is not used for selection because only about 26% of customers churn.
4. XGBoost hyper-parameters tuned with Optuna (40 trials). The decision threshold is the one with the best F1 on out-of-fold training predictions.
5. Interpretation with SHAP and permutation importance; a fairness check of flag rate, recall and false-positive rate across `gender` and `SeniorCitizen`, with bootstrap confidence intervals.

## Limitations and responsible use (summary)

- One snapshot of one company's customers. The model finds associations, not causes, and may not transfer to another operator or time period.
- Senior citizens are flagged more often and wrongly flagged more often (false-positive rate 45% vs 20% at the model's 0.34 threshold). Removing the age column does not remove this, because other columns act as proxies.
- Predicted probabilities are not calibrated (the churn class is weighted during training), so they rank customers well but should not be read as exact chances.
- Intended only for offering *benefits* (discounts, a service call) with a person reviewing the list, never for penalising customers or setting prices.

## AI assistance disclosure

As the course guidelines require, we disclose that the **code** in this repository (the `src/` package, `app.py`, the tests and the analysis notebook), this README and a first draft of the presentation slides were produced with the help of **Claude (Anthropic)**, an AI assistant. Every member has gone through the code and can explain it. The **report was written by the group members ourselves**, without AI writing or rewriting tools.

## Team contributions

| Member | Main responsibility |
|---|---|
| Shanawar Taha | |
| Taiba Saleem | |
| Hassan Nawaz | |

## References

- Dataset: BlastChar, *Telco Customer Churn*, Kaggle, <https://www.kaggle.com/datasets/blastchar/telco-customer-churn> (IBM sample data).
- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
- Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016.
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
- Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019.
- Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS 2017.
- Streamlit, <https://streamlit.io>; pandas, NumPy, Matplotlib, seaborn.
