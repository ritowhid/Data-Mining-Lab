# Climate Analysis — Rain Tomorrow Prediction

A Data Mining course project that predicts whether it will rain tomorrow using
real Australian weather station data. It covers the full Data Mining Lab Manual
(Labs 1–12): preprocessing, EDA, association rules, classification, clustering,
outlier detection and ensembles, plus an interactive Streamlit app.

## Problem Statement

Rain forecasting affects everyday decisions — agriculture, travel, event
planning — and is a well-suited problem for Data Mining because the outcome
(`RainTomorrow`: Yes/No) depends on a mix of numeric and categorical weather
observations recorded the same day. This project builds and compares
classification models to predict it, explores the data with clustering and
association rule mining, and wraps the best of the three required models in an
interactive web app.

## Objective

- Predict `RainTomorrow` (0 = No Rain, 1 = Rain) from same-day weather
  observations.
- Train and fairly compare **three required** classification models
  (Logistic Regression, Decision Tree, Naive Bayes) on identically
  preprocessed data, then compare them with an SVM and a Random Forest.
- Apply clustering, association rule mining and anomaly detection to the same
  data.
- Provide an interface where a user enters weather values and receives an
  instant prediction, and where forecast results and lab findings can be
  browsed.

## Dataset

- **Source:** `data/Weather Training Data.csv` (~99.5k rows, labeled) and
  `data/Weather Test Data.csv` (~42.7k rows, unlabeled — used only for
  forecasting, not for evaluation).
- **Features:** Location, temperature (min/max, 9am/3pm), rainfall,
  evaporation, sunshine hours, wind (gust + 9am/3pm direction and speed),
  humidity (9am/3pm), atmospheric pressure (9am/3pm), cloud cover (9am/3pm),
  and whether it rained today.
- **Target:** `RainTomorrow` — imbalanced at roughly 77.5% No Rain / 22.5%
  Rain, which shaped several decisions below (see Limitations).
- **Data quality notes:** `Sunshine` and `Evaporation` are missing in
  ~43–47% of rows; `Cloud9am`/`Cloud3pm` in ~37–40%; `Pressure9am/3pm` in
  ~10%. 30 duplicate weather records (about 0.03%) exist when `row ID` is ignored; they were left in place as negligible.

## Data Mining Techniques

**Classification** is the main technique: `RainTomorrow` is a discrete
category, so classification (rather than regression) is appropriate.
Clustering, association rules and anomaly detection are applied as supporting
techniques, as the lab manual requires.

## Models Used

| Model | Role | Key settings |
|---|---|---|
| Logistic Regression | Required model; **used by the app** | `class_weight='balanced'`, `max_iter=1000` |
| Decision Tree | Required model | `max_depth=10`, `min_samples_leaf=20`, `class_weight='balanced'` |
| Naive Bayes (Gaussian) | Required model | dense-conversion step added (GaussianNB requires dense input) |
| SVM (RBF kernel, tuned) | Lab 8 | tuned by cross-validation on a 20k-day subsample |
| Random Forest | Lab 11 | 300 trees |

All are trained as complete scikit-learn `Pipeline`s (preprocessing +
classifier bundled together), on an 80/20 **stratified** train/validation
split of the labeled training data (the provided test file has no labels, so
it can't be used for evaluation). Clustering uses K-Means, hierarchical
(Ward) clustering and DBSCAN; association rules use Apriori and FP-Growth
(`mlxtend`); anomaly detection uses Z-score, IQR and Isolation Forest.

## Lab Manual Coverage

| Lab | Topic | Where |
|---|---|---|
| 1 | Python basics, CSV with pandas | `Lab01_Python_Basics.ipynb` |
| 2 | Preprocessing (missing values, duplicates, encoding, scaling, statistics) | `Lab02a_Data_Understanding.ipynb`, `Lab02b_Data_Preprocessing.ipynb` |
| 3 | Visualization and EDA | `Lab03_EDA.ipynb` |
| 4 | Apriori | `Lab04_Apriori.ipynb` |
| 5 | FP-Growth | `Lab05_FP_Growth.ipynb` |
| 6 | Decision Tree | `Lab06_Decision_Tree.ipynb` |
| 7 | Naive Bayes (Gaussian and Multinomial) | `Lab07_Naive_Bayes.ipynb` |
| 8 | SVM (linear and kernel, tuning) | `Lab08_SVM.ipynb` |
| 9 | K-Means | `Lab09_KMeans.ipynb` |
| 10 | Hierarchical clustering and DBSCAN | `Lab10_Hierarchical_and_DBSCAN.ipynb` |
| 11 | Z-score, IQR, Isolation Forest, Random Forest, feature importance | `Lab11_Outliers_and_Ensembles.ipynb` |
| 12 | End-to-end mini project: train, evaluate, compare, final walkthrough | `Lab12a_Model_Training`, `Lab12b_Model_Evaluation`, `Lab12c_End_to_End_Mini_Project`, `Lab12d_Final_Walkthrough` (.ipynb) |

Every lab has its own notebook, and the file number matches the lab number.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, mlxtend, SciPy,
Joblib, Jupyter Notebook, Streamlit.

## Project Structure

```
CLIMATE-ANALYSIS/
├── app/
│   ├── app.py                    # Streamlit page 1: enter weather, get a prediction
│   ├── utils.py                  # Shared helpers: load model, predict, batch predict, log
│   └── pages/
│       ├── 1_Prediction_Results.py   # Forecasts for the test file / uploaded CSV / history
│       ├── 2_Model_Comparison.py     # Five classifiers side by side
│       └── 3_Lab_Results.py          # Rules, trees, clusters, outliers, importances
├── data/                         # Raw CSVs and the train/validation/test splits
├── models/
│   ├── preprocessor.pkl          # Unfitted preprocessing recipe
│   ├── logistic_regression.pkl   # Full pipelines (preprocessing + model)
│   ├── decision_tree.pkl
│   ├── naive_bayes.pkl
│   ├── svm.pkl
│   ├── random_forest.pkl         # ~66 MB
│   ├── kmeans.pkl
│   └── best_model.pkl            # Copy of the winning required model (used by the app)
├── notebooks/                    # Lab01 to Lab12, one notebook per lab
├── outputs/
│   ├── figures/                  # Saved charts from EDA, labs and evaluation
│   ├── predictions/              # prediction_log.csv (app) and test_predictions.csv (notebook 11)
│   └── reports/                  # Metric tables written by the notebooks
├── presentation/
├── README.md
└── requirements.txt
```

## How to Install Dependencies

```
cd CLIMATE-ANALYSIS
pip install -r requirements.txt
```

## How to Run the Notebooks

Run from the `notebooks/` folder in this order. Lab12a and Lab12b come early because
Labs 7 and 12c use the models and splits they save:

1. `Lab01_Python_Basics.ipynb`
2. `Lab02a_Data_Understanding.ipynb`
3. `Lab02b_Data_Preprocessing.ipynb` — produces the split CSVs and `preprocessor.pkl`
4. `Lab03_EDA.ipynb`
5. `Lab12a_Model_Training.ipynb` — produces the three required model files and `best_model.pkl`
6. `Lab12b_Model_Evaluation.ipynb`
7. `Lab04_Apriori.ipynb`, `Lab05_FP_Growth.ipynb`
8. `Lab06_Decision_Tree.ipynb`, `Lab07_Naive_Bayes.ipynb`
9. `Lab08_SVM.ipynb` — creates `svm.pkl`
10. `Lab09_KMeans.ipynb`, then `Lab10_Hierarchical_and_DBSCAN.ipynb` (loads `kmeans.pkl`)
11. `Lab11_Outliers_and_Ensembles.ipynb` — creates `random_forest.pkl`
12. `Lab12c_End_to_End_Mini_Project.ipynb` — compares all five models and writes
    `final_model_comparison.csv` and `test_predictions.csv`, which the app pages read
13. `Lab12d_Final_Walkthrough.ipynb` — integrated walkthrough, best for demoing

Only steps 3 and 5 are required for the prediction page of the app.

## How to Run the Streamlit App

```
cd CLIMATE-ANALYSIS
python -m streamlit run app/app.py
```

(Use `python -m streamlit run app/app.py` if the `streamlit` command isn't on
your PATH.) The main page is the input form; every prediction is logged to
`outputs/predictions/prediction_log.csv`. The sidebar links to three more pages:

- **Prediction Results** — forecasts for all 42,677 days of the test file
  (filter by location, see confidence, download), predictions for a CSV you
  upload, and the history of single predictions.
- **Model Comparison** — the five classifiers ranked by any metric.
- **Lab Results** — association rules, trees, SVM, clusters and outliers.

## Example Prediction

**Input (rain-favoring day):** Sydney, Humidity3pm 75%, Pressure3pm 1005 hPa,
Sunshine 3.0 hrs, Cloud3pm 8, RainToday = Yes.
**Output:** `Rain Tomorrow: YES` — probability **95.9%**.

**Input (dry-favoring day, same location/date):** Humidity3pm 20%,
Pressure3pm 1025 hPa, Sunshine 12.0 hrs, Cloud3pm 1, RainToday = No.
**Output:** `Rain Tomorrow: NO` — probability **0.2%**.

## Results

Evaluated on the validation split (never used for training), Rain = positive class:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.834 | 0.616 | 0.694 | **0.653** | **0.881** |
| SVM (RBF, tuned) | 0.803 | 0.542 | **0.782** | 0.640 | 0.878 |
| **Logistic Regression** (app) | 0.790 | 0.522 | 0.771 | 0.623 | 0.868 |
| Decision Tree | 0.775 | 0.500 | 0.742 | 0.597 | 0.843 |
| Naive Bayes | 0.661 | 0.370 | 0.722 | 0.489 | 0.752 |

- Among the **three required models**, Logistic Regression is best on every
  metric, so it is saved as `best_model.pkl` and used by the app. F1 is the
  selection criterion, chosen over raw accuracy because of the ~77.5/22.5
  class imbalance.
- Across all five, the Random Forest has the best F1, precision and ROC-AUC,
  and the SVM has the best recall. Missing a rainy day (false negative) is
  usually costlier than a false alarm, so recall matters as well as F1.
- **Clustering:** K-Means (k=3) finds a wet, windy group of days (about 22%)
  followed by rain about 48% of the time, versus about 15% for the other two
  groups. DBSCAN merges almost everything into one cluster.
- **Association rules:** 13 rules point to `RainTomorrow=Rain`; the strongest
  combine high afternoon humidity with strong gusts, low pressure or low
  sunshine (lift up to 2.9). Apriori and FP-Growth return identical itemsets.
- **Anomalies:** Isolation Forest flags about 2% of days, and those days are
  followed by rain about 55% of the time (versus 22%), so they are extreme
  weather, not bad data; they were kept.

## Limitations

- Several features have substantial missing data (up to ~47%), handled with
  imputation rather than removal.
- Class imbalance limits precision on the Rain class for every model
  (0.37–0.62) — there's a real trade-off between catching more rainy days and
  reducing false alarms. The deployed model forecasts rain on about 33% of the
  test days, well above the ~22% base rate, because of `class_weight='balanced'`.
- Evaluation uses a single train/validation split rather than k-fold
  cross-validation.
- The tuned SVM was trained on a 20k-day subsample, and hierarchical
  clustering and DBSCAN were run on subsamples, because they scale poorly.
- Naive Bayes's independence assumption is a poor fit for correlated weather
  features (e.g. humidity and cloud cover), which shows in its lower scores.

## Future Improvements

- Use the Random Forest (or a tuned gradient-boosting model) in the app if
  maximum accuracy matters more than model size and recall.
- Location-specific models, since rain patterns likely differ across the 49
  stations.
- Tune the probability threshold (instead of the default 0.5) to explicitly
  trade off precision vs recall.
- k-fold cross-validation for a more robust performance estimate.
- Time-series features (yesterday's pressure change, season).
