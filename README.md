# Student Performance Prediction Using Machine Learning

**Course:** CSE 431 — Machine Learning  
**Program:** B.Sc. in Computer Science and Engineering  

An end-to-end multiclass classification study predicting students' final academic letter grades (`final_grade`) from seven numerical academic and study-habit features across 1,000 student records.

---

## Project Structure

```text
.
├── Student_Performance_Prediction_Assignment.ipynb   # Main analysis, EDA, modeling, and ablation notebook
├── student_data.csv                                  # 1,000-record student performance dataset
├── figures/                                          # Generated visualizations (300 DPI PNG)
│   ├── fig1_target_distribution.png
│   ├── fig2_eda_four_required.png
│   ├── fig3_eda_other_features.png
│   ├── fig4_correlation_heatmap.png
│   ├── fig5_confusion_matrices_all_models.png
│   ├── fig6_model_comparison.png
│   ├── fig7_per_class_f1_heatmap.png
│   ├── fig8_feature_selection_gpa.png
│   └── fig9_feature_importance.png
└── README.md
```

---

## Dataset Overview

- **Source:** [Student Performance Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/ovxngca/student-performance-prediction-dataset) — CSV retrieved from the dataset author's linked source repository ([`ovxncdev/student-analytics-platform`](https://github.com/ovxncdev/student-analytics-platform)), as the Kaggle archive only bundles the serialized model files.
- **Records:** 1,000 students, 0 missing values, 0 duplicate rows.
- **Input Features (7):**
  - `attendance_percentage` (float, 51.88–100.00)
  - `quiz_average` (float, 42.26–100.00)
  - `assignment_average` (float, 49.32–100.00)
  - `midterm_score` (float, 33.15–100.00)
  - `participation_score` (int, 2–10)
  - `study_hours_per_week` (float, 0.0–20.0)
  - `previous_gpa` (float, 0.99–4.00)
- **Target Variable:** `final_grade`
  - **A:** 331 (33.1%)
  - **B:** 473 (47.3%)
  - **C:** 170 (17.0%)
  - **D:** 26 (2.6%)
  - **F:** 0 (0.0%; minimum `final_score` is 60.80)
- **Leakage Prevention:** Outcome columns (`final_grade`, `final_score`, `pass_fail`) and administrative identifiers (`student_id`, `name`, `email`) are excluded from the input feature matrix. Feature standardization (`StandardScaler`) is fitted strictly inside scikit-learn `Pipeline` objects on training folds.

---

## Model Evaluation Summary

All six classifiers were evaluated on a stratified 80/20 train–test split (800 train / 200 test, `random_state=42`) alongside 5-fold stratified cross-validation:

| Model | Test Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | F1-Score (Macro) | 5-Fold CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian Naïve Bayes** | **82.00%** | **0.8253** | **0.8200** | **0.8177** | **0.7903** | 71.88% ± 4.52% |
| **Logistic Regression** | 81.00% | 0.8146 | 0.8100 | 0.8060 | 0.7686 | **75.00% ± 3.06%** |
| **Support Vector Machine (RBF)** | 80.00% | 0.8017 | 0.8000 | 0.7945 | 0.7211 | 71.75% ± 2.07% |
| **Random Forest (200 trees)** | 79.00% | 0.8008 | 0.7900 | 0.7861 | 0.7593 | 71.00% ± 2.73% |
| **K-Nearest Neighbors (`k=7`)** | 76.00% | 0.7647 | 0.7600 | 0.7563 | 0.7008 | 67.00% ± 1.74% |
| **Decision Tree (`max_depth=6`)** | 68.00% | 0.6867 | 0.6800 | 0.6799 | 0.6857 | 64.00% ± 3.03% |

### Key Findings

- **Strongest Predictors:** `midterm_score` (`r = 0.70`, ANOVA `F = 266.93`) and `quiz_average` (`r = 0.60`, `F = 147.23`) are the primary drivers of final grade, followed by `attendance_percentage` (`r = 0.51`) and `assignment_average` (`r = 0.48`).
- **Adjacent-Only Errors & Difficult Classes:** Across all six models, every misclassification occurs strictly between adjacent grades (no A–C or A–D confusion). **Grade C** recorded the lowest six-model mean F1-score (`0.660`), while minority **Grade D** (`2.6%` of records) saw recall drop to `40%` in KNN and SVM (highest in Logistic Regression at `80%`).
- **Effect of `previous_gpa`:** Removing `previous_gpa` reduces held-out test accuracy by only `0.0–1.5` percentage points across models while slightly improving 5-fold CV accuracy for four of six models (KNN `+2.12` pp, Naïve Bayes `+1.38` pp, SVM `+0.75` pp, Random Forest `+0.62` pp). In practice, prior GPA is most useful as a lightweight early-semester baseline before live coursework data become available.

---

## How to Run

### Prerequisites

- Python 3.10+
- Required packages: `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`

Install dependencies:

```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn jupyter
```

### Execute the Notebook

```bash
jupyter notebook Student_Performance_Prediction_Assignment.ipynb
```

Running all cells from top to bottom reproduces all tables, evaluation metrics, feature-selection comparisons, and figures saved to `figures/`.
