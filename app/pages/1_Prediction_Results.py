"""
Prediction Results page.

Shows rain forecasts in three ways:
  1. the unlabeled test file, predicted by the saved best model
  2. any CSV the user uploads (same weather columns)
  3. the history of single predictions made on the main page
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import utils

st.set_page_config(page_title="Prediction Results", page_icon="🌧️", layout="wide")


@st.cache_resource
def get_model():
    return utils.load_model()


@st.cache_data
def get_test_predictions():
    """Read the file written by notebook 11; build it from X_test.csv if it is missing."""
    path = utils.OUTPUTS_DIR / "predictions" / "test_predictions.csv"
    if path.exists():
        return pd.read_csv(path)
    raw = pd.read_csv(utils.PROJECT_ROOT / "data" / "Weather Test Data.csv")
    res = utils.predict_batch(get_model(), raw)
    return res[["row ID", "Location", "PredictedRainTomorrow", "RainProbability"]]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


st.title("🌧️ Prediction Results")
st.write(
    "Rain-tomorrow forecasts from the saved **best model** "
    "(Logistic Regression, the winner of the three required models)."
)

tab_test, tab_upload, tab_history = st.tabs(
    ["Test-set forecast", "Upload your own CSV", "Prediction history"]
)

# ---------------------------------------------------------------------------
# 1. Test-set forecast
# ---------------------------------------------------------------------------
with tab_test:
    preds = get_test_predictions()
    st.caption(
        "These are the days in `Weather Test Data.csv`. That file has no "
        "`RainTomorrow` column, so these are forecasts, not scored results."
    )

    locations = sorted(preds["Location"].unique())
    chosen = st.multiselect("Filter by location (empty = all locations)", locations)
    view = preds[preds["Location"].isin(chosen)] if chosen else preds

    n_days = len(view)
    n_rain = int((view["PredictedRainTomorrow"] == "Yes").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Days forecast", f"{n_days:,}")
    c2.metric("Forecast: rain", f"{n_rain:,}", f"{n_rain / max(n_days, 1):.1%} of days")
    c3.metric("Forecast: no rain", f"{n_days - n_rain:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Share of days forecast as rainy, by location")
        by_loc = (
            view.assign(rain=(view["PredictedRainTomorrow"] == "Yes").astype(int))
            .groupby("Location")["rain"].mean()
            .sort_values(ascending=False)
            .head(15)
        )
        st.bar_chart(by_loc)
    with right:
        st.subheader("How confident is the model?")
        bins = pd.cut(view["RainProbability"], bins=[i / 10 for i in range(11)], include_lowest=True)
        hist = bins.value_counts().sort_index()
        hist.index = [f"{iv.left:.1f}-{iv.right:.1f}" for iv in hist.index]
        st.bar_chart(hist)
        st.caption("Probability of rain; days above 0.5 are forecast as rain.")

    st.subheader("Forecast table")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "Download these predictions (CSV)", to_csv_bytes(view), "test_predictions.csv", "text/csv"
    )

# ---------------------------------------------------------------------------
# 2. Upload your own CSV
# ---------------------------------------------------------------------------
with tab_upload:
    st.write(
        "Upload a CSV that contains the same weather columns as the training data. "
        "Missing values are allowed; the model fills them exactly as it did in training."
    )
    with st.expander("Required columns"):
        st.code(", ".join(utils.FEATURE_COLUMNS))

    uploaded = st.file_uploader("Weather CSV", type="csv")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            result = utils.predict_batch(get_model(), data)
        except ValueError as err:
            st.error(str(err))
        except Exception as err:  # unexpected value types, unreadable file, ...
            st.error(f"Could not make predictions from this file: {err}")
        else:
            n_rain = int((result["PredictedRainTomorrow"] == "Yes").sum())
            st.success(f"{len(result):,} rows predicted; {n_rain:,} forecast as rain.")
            st.dataframe(result, use_container_width=True, hide_index=True)
            st.download_button(
                "Download results (CSV)", to_csv_bytes(result), "my_predictions.csv", "text/csv"
            )

# ---------------------------------------------------------------------------
# 3. Prediction history
# ---------------------------------------------------------------------------
with tab_history:
    log_path = utils.OUTPUTS_DIR / "predictions" / "prediction_log.csv"
    if not log_path.exists():
        st.info("No predictions yet. Make one on the main page and it will appear here.")
    else:
        log = pd.read_csv(log_path)
        n_rain = int((log["PredictedRainTomorrow"] == "YES").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Predictions made", len(log))
        c2.metric("Rain", n_rain)
        c3.metric("No rain", len(log) - n_rain)
        st.dataframe(log.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button(
            "Download history (CSV)", to_csv_bytes(log), "prediction_log.csv", "text/csv"
        )
