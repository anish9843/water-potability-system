# Water Potability System Using XGBoost

Final year project — **Anish Bajagain (00021586), EC3319**

A screening tool that estimates whether a water sample is likely to be potable from nine physicochemical measurements, explains which measurements drove the result, and refers borderline samples to a laboratory. It is built around a leakage-free XGBoost pipeline and a Flask web dashboard.

> **Screening tool only.** The model is trained on a public dataset, does not measure bacteria, heavy metals or other contaminants, and must not be used as proof that water is safe to drink.

## Results at a glance

Final results on the 656-sample held-out test set (used once):

| Metric | XGBoost | Baseline (always "non-potable") |
|---|---|---|
| ROC-AUC | **0.670** (95% CI 0.627–0.710) | 0.500 |
| Accuracy | **63.4%** (95% CI 59.8–67.1%) | 61.0% |
| Precision / Recall / F1 | 53.5% / 47.3% / 0.502 | – |
| Unsafe water called potable | 105 → **63** with the 0.40–0.60 "uncertain → lab" zone | – |

Cross-validated ROC-AUC on the training data was 0.688 ± 0.014.

The same pipeline reaches **ROC-AUC 0.986** on a second dataset (Kaggle "Water Quality", `is_safe`). The modest result on the main dataset therefore comes from the weak signal in its features (every single feature has ROC-AUC 0.50–0.52 on its own), not from the method.

| Algorithm | Main dataset test ROC-AUC | Second dataset test ROC-AUC |
|---|---|---|
| Logistic Regression | 0.550 | 0.839 |
| Decision Tree | 0.615 | 0.967 |
| Random Forest | 0.678 | 0.981 |
| SVM (RBF) | 0.650 | 0.955 |
| **XGBoost** | **0.670** | **0.986** |

![ROC-AUC of five algorithms on both datasets](results/comparison/cross_dataset/fig13_c1_cross_dataset_roc_auc.png)

## Method

1. **Split first:** stratified 80/20 train/test split (seed 42), saved to `models/split_indices.json`. The test set is used once, in step 7.
2. **Preprocessing pipeline** (fitted on training folds only):
   - pH below 2 or above 12 set to missing;
   - standardisation (z-score);
   - KNN imputation (k = 5);
   - SMOTE class balancing (training folds only; never applied to validation, test or app inputs).
3. **Model:** XGBoost tuned with GridSearchCV over 160 combinations, 5-fold stratified CV, selected by ROC-AUC. Final settings: 100 trees, max depth 11, learning rate 0.05, subsample 0.8.
4. **Calibration:** Platt scaling on out-of-fold scores corrects the probability inflation caused by SMOTE (mean 43.5% → 39.0%, true share 39.0%).
5. **Uncertain zone:** scores 0.40–0.60 are reported as "Uncertain — laboratory test required" (band fixed before testing).
6. **Explanations:** per-prediction TreeSHAP contributions; overall, pH and Sulfate are the most influential features.
7. **Reference-limit check:** a separate rule-based comparison with WHO and US EPA limits, kept apart from the ML prediction.

Every preprocessing choice was compared with alternatives in cross-validation using a rule fixed in advance: keep the proposal's choice unless an alternative is better by more than one standard deviation.

## Repository structure

```
app/            Flask web app (app.py, history.py, templates/, static/chart.umd.js)
src/            Shared code: config, data loading, preprocessing, model, predict, reference limits,
                algorithm comparison, second dataset, synthetic data generator
notebooks/      Step-by-step notebooks (run in order, Google Colab or Jupyter)
data/           water_potability.csv (main) and water_quality.csv (second dataset)
models/         Trained pipeline, calibrator, portable XGBoost JSON, split indices, model card
results/        Figures (300 dpi) and tables for the report
run_app.bat     One-click start on Windows
```

### Notebooks

| Notebook | Purpose |
|---|---|
| 01_setup | Environment check and requirements |
| 02_load_inspect | Load and inspect the data |
| 03_eda | Exploratory data analysis (7 figures) |
| 04_split | Stratified train/test split |
| 05_preprocessing | Cleaning, scaling, imputation, SMOTE, comparisons and leakage checks |
| 05b_consistency | Ten data-consistency checks |
| 06_training | GridSearchCV, learning curve, calibration, uncertain zone, explanations |
| 06c_loss_curves | Training vs validation loss per boosting round |
| 07_evaluation | Single test-set evaluation with bootstrap confidence intervals |
| 08_finalise | Model card, input validation and prediction function |
| 09_backend | 21 automated tests of the Flask API |
| 11_reference_importance | XGBoost gain importance and reference-limit analysis |
| 12_model_comparison | Logistic Regression, Decision Tree, Random Forest, SVM vs XGBoost |
| 13_second_dataset | The same protocol on the Kaggle "Water Quality" dataset |

## Running the web app

**Windows:** double-click `run_app.bat`, wait for "Open http://127.0.0.1:5000", then open that address in a browser. Keep the window open while using the app.

**Any system:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app/app.py
```

Then open <http://127.0.0.1:5000>.

The dashboard has six tabs: **Overview**, **Check a sample** (with explanations and the reference-limit chart), **History** (saved locally in `data/history.db`), **Batch check (CSV)**, **Model performance**, and **About**. The original single-page version is at `/classic`.

### Example inputs

| Measurement | Potable example | Non-potable example |
|---|---|---|
| pH | 7.27 | 8.89 |
| Hardness (mg/L) | 155.16 | 171.84 |
| Solids (ppm) | 31161.37 | 19113.01 |
| Chloramines (ppm) | 3.18 | 6.5 |
| Sulfate (mg/L) | 244.8 | 404.1 |
| Conductivity (µS/cm) | 506.01 | 399.67 |
| Organic carbon (ppm) | 17.39 | 17.62 |
| Trihalomethanes (µg/L) | 73.12 | 76.83 |
| Turbidity (NTU) | 3.79 | 2.99 |
| Model output | Likely potable (88%) | Likely NOT potable (9%) |

Both are real test-set samples chosen to show each outcome; typical samples are less clear-cut.

## Datasets

- **Water Potability** (main): Kaggle, "Water Quality — Drinking water potability". 3,276 samples, 9 features, `Potability` label.
- **Water Quality** (second): Kaggle, "Water Quality" (`waterQuality1.csv`). 7,999 rows (7,996 after removing 3 rows with corrupt values), 20 features, `is_safe` label. The copy here was taken from a public mirror; check the Kaggle page for the original source and licence.

## Limitations

- The main dataset carries very weak signal, and its labels are not consistent with WHO/EPA limits (every sample breaks at least one).
- Test accuracy is not clearly above the 61% majority baseline; ROC-AUC is the headline metric.
- The same train/test split (seed 42) was used in an earlier version of the project, so the test set is not completely unseen.
- No microbiological or heavy-metal measurements; not a regulatory safety assessment.

## Reproducibility

All randomness uses seed 42, the split indices are saved, and the XGBoost booster is also exported in XGBoost's portable JSON format (`models/portable/`), which was verified to reproduce the evaluated predictions exactly.
