# 🧠 Stroke Prediction using Machine Learning

Predicting whether a patient is at risk of a stroke from demographic, lifestyle and medical data, with a focus on **catching real stroke cases** in a heavily imbalanced dataset rather than chasing a misleading accuracy score.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=flat)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

---

## 📌 Highlights

- **5,109 patient records, only 4.87% stroke cases.** A model that always says "no stroke" scores ~95% accuracy while missing every patient, so models are judged on **Recall, F1 and ROC-AUC** instead.
- **SMOTE raised Logistic Regression's recall from 2% to 80%** on the untouched test set: it now catches **40 of the 50** stroke patients instead of 1.
- **4 models compared** (Logistic Regression, Decision Tree, Random Forest, XGBoost) using the same split and **stratified 5-fold cross-validation**.
- **Leak-free pipeline:** imputation, scaling, encoding and SMOTE all run inside an `imblearn` pipeline fitted on training data only.
- **Explainable:** feature importance from three models agrees that **age** and **hypertension** are the strongest risk factors.

---

## 🎯 Objectives

1. **Data preparation & EDA:** clean the data (missing BMI, rare "Other" gender, "Unknown" smoking status), encode and scale features, and explore how risk factors relate to stroke.
2. **Handle class imbalance:** compare every model trained on the original data vs. SMOTE-balanced data.
3. **Build & compare 4 ML models** with cross-validation and a held-out test set.
4. **Select the best model and identify the key risk factors.**

---

## 📊 Dataset

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Kaggle, fedesoriano): 5,110 rows, 12 columns.

| Type | Features |
|---|---|
| Numeric | `age`, `avg_glucose_level`, `bmi` |
| Binary | `hypertension`, `heart_disease` |
| Categorical | `gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status` |
| Target | `stroke` (1 = stroke, 0 = no stroke) |

![Target distribution](images/target_distribution.png)

---

## 🛠 Approach

```
Raw data ──► Cleaning ──► Stratified 80/20 split
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
   Training set (4,087)                       Test set (1,022), never touched
          │
   imblearn Pipeline
   ├─ Median imputation (BMI) + StandardScaler
   ├─ One-hot encoding for categoricals
   ├─ SMOTE (training folds only)
   └─ Model: LR / DT / RF / XGBoost
          │
   Stratified 5-fold CV  ──►  Final evaluation on test set
```

---

## 🏆 Results (test set, with SMOTE)

| Rank | Model | Recall | ROC-AUC | F1 | Precision | Accuracy |
|:-:|---|:-:|:-:|:-:|:-:|:-:|
| 🥇 1 | **Logistic Regression** | **0.80** | **0.840** | **0.229** | 0.133 | 0.736 |
| 2 | Decision Tree | 0.58 | 0.744 | 0.195 | 0.117 | 0.766 |
| 3 | Random Forest | 0.42 | 0.795 | 0.225 | 0.153 | 0.858 |
| 4 | XGBoost | 0.24 | 0.791 | 0.216 | 0.197 | 0.915 |

Models are ranked by **Recall first** (in medical screening, missing a stroke patient is far worse than a false alarm), then ROC-AUC, then F1. Logistic Regression's 5-fold CV ROC-AUC of **0.835 ± 0.024** confirms the test result is stable.

### Without vs with SMOTE

| Model | Recall without SMOTE | Recall with SMOTE |
|---|:-:|:-:|
| Logistic Regression | 0.02 | **0.80** |
| Decision Tree | 0.00 | **0.58** |
| Random Forest | 0.00 | **0.42** |
| XGBoost | 0.04 | **0.24** |

![SMOTE comparison](images/smote_comparison.png)

### ROC curves and confusion matrices

![ROC curves](images/roc_curves.png)
![Confusion matrices](images/confusion_matrices.png)

---

## 🔍 Key Risk Factors

![Feature importance](images/feature_importance.png)

- **Age** is by far the strongest predictor in all three models.
- **Hypertension** ranks second in all three.
- Average glucose level, BMI and heart disease contribute smaller effects.

These match well-known medical risk factors, which suggests the models learned sensible patterns rather than noise.

<details>
<summary>More EDA plots</summary>

![Numeric features](images/numeric_features.png)
![Stroke rate by category](images/stroke_rate_by_category.png)
![Correlation heatmap](images/correlation_heatmap.png)

</details>

---

## ⚠️ Limitations & Future Work

- Only ~250 stroke cases limits how much the models can learn.
- **Precision is low (~13%):** the best model raises many false alarms. That's acceptable for a first screening step but not for diagnosis.
- Next steps: decision-threshold tuning, hyperparameter search (GridSearchCV), other balancing methods (class weights, SMOTE-ENN), and SHAP for per-patient explanations.

> This is an academic machine-learning project, not a medical tool.

---

## 🚀 Run It Yourself

```bash
git clone https://github.com/SATYA-ROY-67/Stroke-Prediction-ML.git
cd Stroke-Prediction-ML
pip install -r requirements.txt
```

1. Download `healthcare-dataset-stroke-data.csv` from [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and place it in the project folder.
2. Open `Stroke_Prediction.ipynb` in Jupyter and run all cells.

---

## 📂 Project Structure

```
Stroke-Prediction-ML/
├── Stroke_Prediction.ipynb   # Full analysis: EDA, SMOTE, 4 models, evaluation
├── images/                   # Plots used in this README
├── requirements.txt
└── README.md
```

---

## 👨‍💻 Author

**Satyajeet Roy Chaudhary**, B.Tech CSE, Lovely Professional University
[GitHub](https://github.com/SATYA-ROY-67) · [LinkedIn](https://www.linkedin.com/in/satyaroy45/)
