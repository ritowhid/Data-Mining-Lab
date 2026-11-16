"""
Model Comparison page: the five classifiers side by side, from the table
written by Lab12c_End_to_End_Mini_Project.ipynb.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import utils

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")

FIGURES = utils.OUTPUTS_DIR / "figures"


def show_figure(name, caption=None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure `{name}` not found. Run the notebooks to create it.")


st.title("📊 Model Comparison")

table_path = utils.OUTPUTS_DIR / "reports" / "final_model_comparison.csv"
if not table_path.exists():
    st.warning("Run `notebooks/Lab12c_End_to_End_Mini_Project.ipynb` first; it creates the comparison table.")
    st.stop()

comparison = pd.read_csv(table_path, index_col="Model")

st.write(
    "All five models were evaluated on the **same validation split** "
    "(19,904 days that were never used for training). Rain is the positive class."
)

metric = st.selectbox("Rank models by", list(comparison.columns), index=list(comparison.columns).index("F1-score"))
ranked = comparison.sort_values(metric, ascending=False)

best = ranked.index[0]
c1, c2, c3 = st.columns(3)
c1.metric(f"Best {metric}", best, f"{ranked.loc[best, metric]:.3f}")
c2.metric("Best recall", comparison["Recall"].idxmax(), f"{comparison['Recall'].max():.3f}")
c3.metric("Best precision", comparison["Precision"].idxmax(), f"{comparison['Precision'].max():.3f}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Full table")
    st.dataframe(ranked.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8cf"), use_container_width=True)
with right:
    st.subheader(metric)
    st.bar_chart(ranked[metric])

st.info(
    "**Model used in the app:** Logistic Regression, the best of the three required models "
    "(Logistic Regression, Decision Tree, Naive Bayes). The Random Forest scores higher on F1, "
    "while the SVM and Logistic Regression catch more of the rainy days (higher recall)."
)

st.subheader("What the errors look like")
col_a, col_b = st.columns(2)
with col_a:
    show_figure("11_confusion_matrices.png", "Confusion matrices of the three required models")
with col_b:
    show_figure("12_roc_curves.png", "ROC curves: higher and further left is better")

show_figure("26_final_model_comparison.png", "Precision, recall and F1 for all five models")

with st.expander("How to read these metrics"):
    st.markdown(
        """
- **Precision**: of the days predicted as rain, how many really were followed by rain.
  Low precision means many false alarms.
- **Recall**: of the days that really were followed by rain, how many were caught.
  Low recall means missed rainy days (false negatives).
- **F1**: a single number balancing precision and recall. It is used instead of accuracy
  because about 77% of days are dry, so "always say no rain" would already score 77% accuracy.
- **ROC-AUC**: how well the model ranks rainy days above dry days across all thresholds
  (0.5 = random guessing, 1.0 = perfect).
"""
    )
