"""The final model: preprocessing + tuned XGBoost in one scikit-learn Pipeline.

The hyper-parameters were chosen with Optuna (40 trials, 5-fold cross-validated ROC-AUC
on the training set only); see notebooks/churn_analysis.ipynb, Stage 3.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42

XGB_PARAMS = {
    "n_estimators": 291,
    "learning_rate": 0.024,
    "max_depth": 3,             # shallow trees: each adds a small interaction, limits overfitting
    "min_child_weight": 2,
    "subsample": 0.8077,        # each tree sees ~81% of the rows
    "colsample_bytree": 0.564,  # and ~56% of the features
    "reg_lambda": 0.1163,       # L2 penalty on leaf weights
    "reg_alpha": 0.2749,        # L1 penalty on leaf weights
    "scale_pos_weight": 1.2293, # gives the minority (churn) class a little more weight
}


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # handle_unknown="ignore": a category never seen in training becomes all zeros instead of crashing
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def build_pipeline(**overrides) -> Pipeline:
    """Preprocessing and classifier together, so the preprocessing is only ever fitted on training data."""
    params = {**XGB_PARAMS, **overrides}
    clf = XGBClassifier(**params, eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=1)
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])
