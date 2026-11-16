"""
Lab Results page: the main findings of the data mining labs
(association rules, classification labs, clustering, outliers and ensembles).
Everything shown here is read from files the notebooks created.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import utils

st.set_page_config(page_title="Lab Results", page_icon="🧪", layout="wide")

FIGURES = utils.OUTPUTS_DIR / "figures"
REPORTS = utils.OUTPUTS_DIR / "reports"


def show_figure(name, caption=None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure `{name}` not found. Run the notebooks to create it.")


def show_table(name, index_col=None):
    path = REPORTS / name
    if path.exists():
        st.dataframe(pd.read_csv(path, index_col=index_col), use_container_width=True)
    else:
        st.info(f"Table `{name}` not found. Run the notebooks to create it.")


st.title("🧪 Data Mining Lab Results")
st.write("Results from the lab notebooks, all computed on the real weather dataset.")

tab_assoc, tab_class, tab_cluster, tab_outlier = st.tabs(
    [
        "Association rules (Labs 4-5)",
        "Classification (Labs 6-8)",
        "Clustering (Labs 9-10)",
        "Outliers & ensembles (Lab 11)",
    ]
)

# ---------------------------------------------------------------------------
with tab_assoc:
    st.subheader("Which weather conditions go together with rain tomorrow?")
    rules_path = REPORTS / "association_rules.csv"
    if rules_path.exists():
        rules = pd.read_csv(rules_path)
        c1, c2, c3 = st.columns(3)
        min_lift = c1.slider("Minimum lift", 1.0, float(max(rules["lift"].max(), 1.5)), 1.5, 0.1)
        min_conf = c2.slider("Minimum confidence", 0.0, 1.0, 0.4, 0.05)
        only_rain = c3.checkbox("Only rules that predict RainTomorrow=Rain", value=True)

        shown = rules[(rules["lift"] >= min_lift) & (rules["confidence"] >= min_conf)]
        if only_rain:
            shown = shown[shown["consequent"] == "RainTomorrow=Rain"]
        shown = shown.sort_values(["lift", "confidence"], ascending=False)
        st.caption(f"{len(shown)} of {len(rules):,} rules match.")
        st.dataframe(shown.round(3), use_container_width=True, hide_index=True)
        st.markdown(
            "**Lift above 1** means the conditions make rain more likely than the overall "
            "rate (about 22% of days). Rules such as `Rainfall=Heavy -> RainToday=Yes` are "
            "trivial because both columns describe the same rainfall."
        )
    else:
        st.info("`association_rules.csv` not found. Run `Lab04_Apriori.ipynb`.")

    st.subheader("Apriori vs FP-Growth")
    show_table("apriori_vs_fpgrowth.csv", index_col="min_support")
    show_figure("14_apriori_vs_fpgrowth_runtime.png")
    st.caption("Both algorithms return identical itemsets; only the search method differs.")

# ---------------------------------------------------------------------------
with tab_class:
    st.subheader("Decision Tree (Lab 6)")
    show_table("lab6_tree_criteria.csv", index_col="Criterion")
    col_a, col_b = st.columns(2)
    with col_a:
        show_figure("15_tree_depth_sweep.png", "Deeper trees fit the training data better but generalise worse")
    with col_b:
        show_figure("16_decision_tree_depth3.png", "The first three levels of the tree")

    st.subheader("Naive Bayes (Lab 7)")
    show_table("lab7_naive_bayes.csv", index_col="Model")

    st.subheader("Support Vector Machine (Lab 8)")
    show_table("lab8_svm_kernels.csv")
    show_table("lab8_svm_grid_search.csv")
    show_figure("17_svm_linear_vs_rbf.png")

# ---------------------------------------------------------------------------
with tab_cluster:
    st.subheader("K-Means: choosing k")
    show_table("lab9_kmeans_k_scan.csv", index_col="k")
    show_figure("19_kmeans_elbow_silhouette.png", "Elbow method and silhouette score")

    st.subheader("What the three clusters look like")
    show_table("lab9_cluster_profile.csv", index_col="cluster")
    st.caption(
        "The clusters were found without the rain label; the last column was added afterwards "
        "to interpret them."
    )
    show_figure("20_kmeans_clusters_pca.png", "Clusters projected to two dimensions with PCA")

    st.subheader("Hierarchical clustering and DBSCAN")
    show_table("lab10_clustering_comparison.csv", index_col="Method")
    col_a, col_b = st.columns(2)
    with col_a:
        show_figure("21_dendrogram.png", "Dendrogram (Ward linkage)")
    with col_b:
        show_figure("22_dbscan_kdistance.png", "k-distance plot used to choose DBSCAN's eps")

# ---------------------------------------------------------------------------
with tab_outlier:
    st.subheader("Z-score vs IQR vs Isolation Forest")
    col_a, col_b = st.columns(2)
    with col_a:
        show_figure("23_zscore_vs_iqr_thresholds.png")
    with col_b:
        show_figure("24_isolation_forest_scores.png")

    st.subheader("Random Forest and feature importance")
    show_table("lab11_model_comparison.csv", index_col="Model")
    imp_path = REPORTS / "lab11_feature_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path, index_col=0)
        value_col = "permutation (F1 drop)" if "permutation (F1 drop)" in imp.columns else imp.columns[0]
        st.caption(f"Most important features, by {value_col}")
        st.bar_chart(imp[value_col].sort_values(ascending=False))
    show_figure("25_random_forest_feature_importance.png")
