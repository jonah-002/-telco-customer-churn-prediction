<div align="center">
  <h1>🚀 Telco Customer Churn Prediction Pipeline</h1>
  <p><strong>State-of-the-art Machine Learning classification predicting customer retention.</strong></p>

  ![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
  ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?style=for-the-badge&logo=scikit-learn)
  ![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red?style=for-the-badge)
  ![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-green?style=for-the-badge&logo=pandas)

</div>

---

## 📋 Overview
Customer churn is a critical metric for telecom providers. Retaining existing customers is significantly more cost-effective than acquiring new ones. This repository implements an end-to-end, highly optimized machine learning pipeline to preprocess customer data, mitigate class imbalances, and tune multiple advanced models to predict churn with high confidence.

By leveraging **XGBoost**, **Random Forest**, **SMOTE**, and robust **One-Hot Encoding**, this pipeline automatically evaluates and selects the optimal model, currently achieving a highly competitive **ROC-AUC Score of 0.8425**.

---

## 🔬 Key Machine Learning Features

Our pipeline doesn't just train a basic model; it incorporates industry-standard data science techniques directly into the workflow:

*   🔄 **Class Imbalance Handling**: Utilizes **SMOTE** (Synthetic Minority Over-sampling Technique) to artificially generate minority class instances, vastly improving recall for churned customers.
*   🧮 **Advanced Feature Engineering**: 
    *   **Selective Scaling**: Continuous variables are dynamically standard-scaled to ensure equal variance.
    *   **One-Hot Encoding**: Nominal categorical variables are encoded via scikit-learn's `ColumnTransformer` to prevent ordinal bias.
*   ⚙️ **Hyperparameter Tuning**: Uses `RandomizedSearchCV` across a wide grid of parameters to squeeze every drop of performance out of our estimators.
*   🤖 **Multi-Model Evaluation**: Concurrently evaluates both **Random Forest** and **XGBoost** algorithms, automatically picking the champion based on ROC-AUC scoring.

---

## 📊 Model Performance & Visualizations

The pipeline generates high-quality insights straight out of the box, directly visible right here.

### 1. ROC-AUC Curves
Comparing the True Positive Rate against the False Positive Rate. Our tuned Random Forest edges out XGBoost slightly, achieving a stellar `0.8425` AUC.

<p align="center">
  <img src="images/roc_curves.png" width="600" alt="ROC Curves">
</p>

### 2. Feature Importance
What actually drives customer churn? Our model extracts the top 15 features contributing to customer decisions. Contract types and tenure duration heavily influence retention!

<p align="center">
  <img src="images/feature_importance.png" width="600" alt="Feature Importance">
</p>

### 3. Confusion Matrix
A detailed look at the classification accuracy. Thanks to SMOTE, the pipeline successfully flags the majority of actual churn events, minimizing costly false negatives.

<p align="center">
  <img src="images/confusion_matrix.png" width="400" alt="Confusion Matrix">
</p>

---

## 📓 Notebook Walkthrough & Exploratory Screenshots

Below is a step-by-step walkthrough of the exploratory analysis and baseline modeling workflow captured directly from `churn_prediction_notebook.ipynb`:

### 1. Loading & Previewing the Dataset
The raw dataset (`Telco-Customer-Churn.csv`) is loaded into a Pandas DataFrame and inspected with `dataset.head()`. It contains **21 columns** capturing customer demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), account duration (`tenure`), subscribed services (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `DeviceProtection`, `TechSupport`, `StreamingTV`, etc.), billing details, and the target `Churn` label.

<p align="center">
  <img src="images/notebook_data_preview.png" width="750" alt="Dataset Head Preview">
</p>

### 2. Missing Value Check & Descriptive Statistics
Running `dataset.isnull().sum()` confirms **0 null values** across all 21 columns, while `dataset.describe()` summarizes the **7,043 customer records** across numeric fields:
* **`SeniorCitizen`**: Binary indicator with a mean of `0.162` (~16.2% senior citizens).
* **`tenure`**: Ranges from `0` to `72` months, with a mean of `32.37` months and median of `29` months.
* **`MonthlyCharges`**: Ranges from `$18.25` to `$118.75`, with a mean of `$64.76` and median of `$70.35`.

<p align="center">
  <img src="images/notebook_data_summary.png" width="750" alt="Missing Values and Summary Statistics">
</p>

### 3. Target Class Distribution (`Churn`)
Inspecting `dataset['Churn'].value_counts()` and plotting a Seaborn count plot reveals a clear **class imbalance**:
* **`0` (No Churn)**: `5,174` customers (~73.5%)
* **`1` (Churn)**: `1,869` customers (~26.5%)

This imbalance motivates using techniques like SMOTE in the training pipeline so the classifier does not simply favor the majority non-churn class.

<p align="center">
  <img src="images/notebook_churn_distribution.png" width="700" alt="Churn Distribution Count Plot">
</p>

### 4. Feature Encoding & Train-Test Split
After dropping `customerID` (non-predictive identifier) and separating the `Churn` target, the remaining **19 encoded features** are split into training and testing sets using `train_test_split(..., test_size=0.2, random_state=0)`. This produces **`5,634` training rows** (`80%`) and **`1,409` test rows** (`20%`), with categorical attributes converted into numeric representations ready for model training.

<p align="center">
  <img src="images/notebook_train_test_split.png" width="750" alt="Train-Test Split Output">
</p>

### 5. Baseline Confusion Matrix Evaluation
Evaluating `y_test` against `y_pred` on the `1,409` held-out test samples produces the following breakdown:
* **True Negatives (`No Churn` correctly predicted)**: `930`
* **False Positives (`No Churn` predicted as `Churn`)**: `111`
* **False Negatives (`Churn` predicted as `No Churn`)**: `185`
* **True Positives (`Churn` correctly predicted)**: `183`

This corresponds to an overall test accuracy of **~79.0%** (`1,113 / 1,409`), with **~62.2% precision** and **~49.7% recall** on the `Churn` class—highlighting why SMOTE oversampling and hyperparameter tuning in `train.py` are valuable for improving minority-class recall.

<p align="center">
  <img src="images/notebook_confusion_matrix.png" width="600" alt="Notebook Confusion Matrix">
</p>

---

## 🚀 Getting Started

### 1. Clone & Install
Ensure you have Python 3.8+ installed. 
```bash
git clone https://github.com/jonah-002/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction
pip install -r requirements.txt
```

### 2. Prepare the Data
Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in the `data/` folder: `data/Telco-Customer-Churn.csv`.

### 3. Run the Pipeline
Execute the master script to trigger the full pipeline (cleaning, SMOTE, hyperparameter tuning, model comparison, and graph generation):
```bash
python train.py
```
