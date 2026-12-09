# 🎓 Student Dropout Prediction

**A hybrid feature-selection framework with explainable ensemble classification for the early prediction of student dropout.**

Code accompanying the paper:

> M. Yarlagadda and G. V. R. Krishna Reddy Bommareddy, *"A Hybrid Feature Selection Framework with Explainable Ensemble Classification for Early Prediction of Student Dropout,"* 2026 3rd International Conference on Recent Trends in Microelectronics, Automation, Computing and Communications Systems (**ICMACC**), IEEE, 2026.

Universities usually notice a struggling student only after they have left. This project builds a statistically validated, explainable pipeline that flags at-risk students early and shows **why** each student is at risk, so it can serve as the foundation of an early-warning system.

---

## Highlights

| | |
|---|---|
| **Hybrid feature selection** | Four ranking methods (Chi-Square, Mutual Information, LASSO, Random Forest importance) vote; a feature is kept only if **at least two methods agree**. 36 → 15 features. |
| **Leakage-free evaluation** | Stratified **10-fold cross-validation**, with SMOTE applied **inside each training fold only**. |
| **Nine classifiers** | Logistic Regression, Decision Tree, Random Forest, SVM, Naive Bayes, KNN, XGBoost, LightGBM and a Stacking Ensemble. |
| **Statistical validation** | **Friedman test** (χ² = 62.45, p < 0.001) with **Nemenyi post-hoc** comparison and a critical-difference diagram. |
| **Explainability** | **SHAP** summary, bar, dependence and waterfall plots. |

## Results

Stratified 10-fold cross-validation on the UCI dataset (4,424 students, 3 classes: Dropout, Enrolled, Graduate), mean ± std across folds:

| Model | Accuracy | F1 (weighted) | ROC-AUC (weighted OvR) |
|---|---|---|---|
| **XGBoost** | **77.33% ± 1.73** | **76.94%** | **90.43% ± 1.04** |
| **LightGBM** | **77.33% ± 1.73** | **76.94%** | **90.43% ± 1.04** |
| Random Forest | 77.15% ± 1.16 | 77.11% | 89.99% ± 0.84 |
| Stacking Ensemble | 76.04% ± 0.78 | 75.77% | 89.42% ± 0.86 |
| Logistic Regression | 74.23% ± 1.90 | 75.38% | 89.65% ± 0.71 |
| SVM | 73.51% ± 1.48 | 74.83% | 89.41% ± 0.88 |
| Naive Bayes | 72.17% ± 1.78 | 72.15% | 84.14% ± 1.48 |
| Decision Tree | 71.11% ± 1.12 | 71.57% | 83.26% ± 1.19 |
| KNN | 66.84% ± 2.22 | 68.43% | 83.16% ± 1.51 |

The Friedman and Nemenyi tests confirm that the gradient-boosting models **significantly outperform** KNN, Decision Tree, Naive Bayes and SVM.

**What drives dropout?** SHAP analysis shows that **second-semester academic performance**, **tuition-fee payment status** and **age at enrollment** are the strongest predictors.

<p align="center">
  <img src="outputs/figures/hybrid_feature_selection.png" width="48%" alt="Hybrid feature selection votes">
  <img src="outputs/figures/shap_summary.png" width="48%" alt="SHAP summary plot">
</p>
<p align="center">
  <img src="outputs/figures/roc_curves.png" width="48%" alt="ROC curves">
  <img src="outputs/figures/critical_difference.png" width="48%" alt="Critical difference diagram">
</p>

## Pipeline

```
UCI dataset (4,424 × 36)
      │
      ▼
Preprocessing ── label encoding, scaling
      │
      ▼
Hybrid feature selection ── Chi² · Mutual Info · LASSO · RF importance  → keep features with ≥ 2 votes (15)
      │
      ▼
Stratified 10-fold CV ── SMOTE on the training fold only ── 9 classifiers
      │
      ├──► Metrics: accuracy, precision, recall, F1, ROC-AUC (mean ± std)
      ├──► Friedman test + Nemenyi post-hoc → critical-difference diagram
      └──► SHAP explanations
```

## Run it

```bash
git clone https://github.com/BGVRkReddy18/student-dropout-prediction.git
cd student-dropout-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                     # full pipeline, about 1-2 minutes on a laptop
```

Options: `--folds 10` · `--sampling smote` · `--top-k 15` · `--data path/to/file.csv`

> **macOS:** XGBoost needs the OpenMP runtime: `brew install libomp`.

The pipeline writes figures to `outputs/figures/` and tables to `outputs/results/`. The committed outputs are the ones reported in the paper; re-running with newer library versions reproduces them to within about 0.5 percentage points.

## Project structure

```
├── main.py                    # end-to-end pipeline
├── src/
│   ├── data_preprocessing.py  # loading, encoding, scaling, SMOTE
│   ├── feature_selection.py   # hybrid 4-method voting selector
│   ├── classifiers.py         # the nine models
│   ├── evaluation.py          # stratified k-fold evaluation
│   ├── statistical_tests.py   # Friedman, Nemenyi, critical-difference plot
│   ├── explainability.py      # SHAP analysis
│   └── visualization.py       # ROC curves, confusion matrices, comparisons
├── data/students_dropout.csv  # UCI dataset (see below)
└── outputs/
    ├── figures/               # plots used in the paper
    └── results/               # metrics, fold results, statistical tests
```

## Dataset

*Predict Students' Dropout and Academic Success*, UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/697/>
V. Realinho, M. Vieira Martins, J. Machado and L. Baptista (2021). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); included here unmodified, with attribution.

## Tech stack

Python · scikit-learn · XGBoost · LightGBM · imbalanced-learn (SMOTE) · SHAP · SciPy · pandas · NumPy · Matplotlib · Seaborn

## License

Code released under the [MIT License](LICENSE). The dataset keeps its original CC BY 4.0 licence.
