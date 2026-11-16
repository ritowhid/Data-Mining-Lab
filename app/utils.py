"""
Shared helper functions used by the training notebooks and the Streamlit app
(app.py). Keeping these in one importable module means the app and the
notebooks can never accidentally use slightly different logic.
"""

from pathlib import Path

import pandas as pd

# Absolute path to the app/ folder this file lives in. Using this instead of
# a relative path like "../models/..." means the app works no matter what
# directory you launch it from (a very common source of FileNotFoundError
# with Streamlit -- the working directory is wherever your terminal is, not
# necessarily the app/ folder).
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# to_dense
# ---------------------------------------------------------------------------
# Needed specifically because the Naive Bayes model (GaussianNB) requires
# dense input, while our one-hot encoding step produces a sparse matrix by
# default. This lives here (not inside a notebook) for a concrete technical
# reason: scikit-learn Pipelines only pickle a *reference* to a
# FunctionTransformer's function, not its code. A function defined inside a
# notebook lives in a temporary "__main__" module, so a .pkl file saved
# there fails to load anywhere else with an error like
# "Can't get attribute 'to_dense' on <module '__main__'>". Defining it in a
# real importable file fixes that for every notebook and for this app.
def to_dense(X):
    """Convert a sparse matrix to a dense NumPy array; pass dense arrays through unchanged."""
    return X.toarray() if hasattr(X, "toarray") else X


# ---------------------------------------------------------------------------
# Reference values used to build the Streamlit input form
# ---------------------------------------------------------------------------
# Exact values pulled from the real training dataset (data/Weather Training
# Data.csv), so every dropdown option is guaranteed to be a category the
# model actually saw during training.
LOCATIONS = [
    'Adelaide', 'Albany', 'Albury', 'AliceSprings', 'BadgerysCreek', 'Ballarat',
    'Bendigo', 'Brisbane', 'Cairns', 'Canberra', 'Cobar', 'CoffsHarbour',
    'Dartmoor', 'Darwin', 'GoldCoast', 'Hobart', 'Katherine', 'Launceston',
    'Melbourne', 'MelbourneAirport', 'Mildura', 'Moree', 'MountGambier',
    'MountGinini', 'Newcastle', 'Nhil', 'NorahHead', 'NorfolkIsland',
    'Nuriootpa', 'PearceRAAF', 'Penrith', 'Perth', 'PerthAirport', 'Portland',
    'Richmond', 'Sale', 'SalmonGums', 'Sydney', 'SydneyAirport', 'Townsville',
    'Tuggeranong', 'Uluru', 'WaggaWagga', 'Walpole', 'Watsonia', 'Williamtown',
    'Witchcliffe', 'Wollongong', 'Woomera',
]

WIND_DIRECTIONS = [
    'E', 'ENE', 'ESE', 'N', 'NE', 'NNE', 'NNW', 'NW',
    'S', 'SE', 'SSE', 'SSW', 'SW', 'W', 'WNW', 'WSW',
]

RAIN_TODAY_OPTIONS = ['No', 'Yes']

# (min, max, default) for each numeric input, based on the 1st/50th/99th
# percentiles of the real training data -- keeps sliders in a realistic,
# useful range rather than an arbitrary guess.
NUMERIC_FIELD_RANGES = {
    'MinTemp':       (-9.0, 34.0, 12.0),
    'MaxTemp':       (-5.0, 49.0, 23.0),
    'Rainfall':      (0.0, 100.0, 0.0),
    'Evaporation':   (0.0, 30.0, 5.0),
    'Sunshine':      (0.0, 14.5, 8.0),
    'WindGustSpeed': (6.0, 100.0, 39.0),
    'WindSpeed9am':  (0.0, 60.0, 13.0),
    'WindSpeed3pm':  (0.0, 60.0, 19.0),
    'Humidity9am':   (0.0, 100.0, 70.0),
    'Humidity3pm':   (0.0, 100.0, 52.0),
    'Pressure9am':   (980.0, 1041.0, 1018.0),
    'Pressure3pm':   (978.0, 1040.0, 1015.0),
    'Cloud9am':      (0.0, 9.0, 5.0),
    'Cloud3pm':      (0.0, 9.0, 5.0),
    'Temp9am':       (-7.0, 41.0, 17.0),
    'Temp3pm':       (-5.0, 47.0, 21.0),
}

# Column order the trained pipeline expects (must match X_train.csv exactly).
FEATURE_COLUMNS = [
    'Location', 'MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
    'WindGustDir', 'WindGustSpeed', 'WindDir9am', 'WindDir3pm', 'WindSpeed9am',
    'WindSpeed3pm', 'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
    'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm', 'RainToday',
]


# ---------------------------------------------------------------------------
# Model loading and prediction
# ---------------------------------------------------------------------------
def load_model(model_path=None):
    """
    Load a saved scikit-learn Pipeline (preprocessing + classifier bundled
    together) from disk. Because it's a full Pipeline, no separate
    preprocessing code is needed here -- the model handles imputation,
    scaling, and encoding internally, using the exact steps fit during
    training.

    If model_path is not given, defaults to models/best_model.pkl, resolved
    as an absolute path so it works regardless of the current working
    directory the app was launched from.
    """
    import joblib
    if model_path is None:
        model_path = MODELS_DIR / "best_model.pkl"
    return joblib.load(model_path)


def build_input_row(form_values: dict) -> pd.DataFrame:
    """
    Turn a dict of form values (one entry per feature) into a single-row
    DataFrame with columns in the exact order the trained pipeline expects.
    """
    return pd.DataFrame([form_values], columns=FEATURE_COLUMNS)


def predict_rain(model, input_row: pd.DataFrame):
    """
    Run a prediction on a single-row DataFrame of raw weather values.
    Returns (prediction_label, rain_probability) where prediction_label is
    'YES' or 'NO' and rain_probability is a float between 0 and 1.
    """
    prediction = model.predict(input_row)[0]
    probability = model.predict_proba(input_row)[0, 1]
    label = "YES" if prediction == 1 else "NO"
    return label, probability


def log_prediction(input_row: pd.DataFrame, label: str, probability: float):
    """
    Append one prediction (inputs + result) as a row to
    outputs/predictions/prediction_log.csv, creating the file with a header
    on the first call. This is what populates the outputs/predictions/
    folder called for in the project structure.
    """
    import datetime

    log_dir = OUTPUTS_DIR / "predictions"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "prediction_log.csv"

    row = input_row.copy()
    row.insert(0, "timestamp", datetime.datetime.now().isoformat(timespec="seconds"))
    row["PredictedRainTomorrow"] = label
    row["PredictedProbability"] = round(float(probability), 4)

    write_header = not log_path.exists()
    row.to_csv(log_path, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Helpers shared by the lab notebooks (06-12)
# ---------------------------------------------------------------------------
def load_splits():
    """
    Load the train/validation split written by Lab02b_Data_Preprocessing.ipynb.
    Returns X_train, y_train, X_val, y_val (raw, un-transformed features).
    """
    data_dir = PROJECT_ROOT / "data"
    X_train = pd.read_csv(data_dir / "X_train.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv")["RainTomorrow"]
    X_val = pd.read_csv(data_dir / "X_val.csv")
    y_val = pd.read_csv(data_dir / "y_val.csv")["RainTomorrow"]
    return X_train, y_train, X_val, y_val


def evaluate_binary(y_true, y_pred, y_score=None):
    """
    Standard classification metrics for the Rain (1) class, returned as a dict.
    y_score (probabilities or a decision score) is optional and enables ROC-AUC.
    """
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    result = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "F1-score": f1_score(y_true, y_pred),
    }
    if y_score is not None:
        result["ROC-AUC"] = roc_auc_score(y_true, y_score)
    return result


# ---------------------------------------------------------------------------
# Batch prediction (used by notebook 11 and the "Prediction Results" page)
# ---------------------------------------------------------------------------
def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict RainTomorrow for many rows at once. `df` must contain every column
    in FEATURE_COLUMNS (extra columns are kept but ignored by the model;
    missing values are fine, the pipeline imputes them exactly as in training).
    Returns a copy of `df` with two new columns: PredictedRainTomorrow
    ('Yes'/'No') and RainProbability (0-1).
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    X = df[FEATURE_COLUMNS]
    out = df.copy()
    out["RainProbability"] = model.predict_proba(X)[:, 1].round(4)
    out["PredictedRainTomorrow"] = ["Yes" if p == 1 else "No" for p in model.predict(X)]
    return out
