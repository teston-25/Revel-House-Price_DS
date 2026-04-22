# 🏠 House Price Prediction & Model Explainability (SHAP)

<div align="center">

**A machine learning pipeline to predict housing market values and interpret model decisions using Game Theory.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=for-the-badge)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

[📊 View Dataset](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) • [📖 SHAP Documentation](https://shap.readthedocs.io/) • [🐛 Report Bug](https://github.com/yourusername/house-price-shap/issues)

</div>

---

## 📌 Project Overview

This project implements a **Supervised Learning** workflow to predict house prices using a **RandomForestRegressor**. Beyond just making predictions, it focuses on **Model Interpretability** using the **SHAP** (SHapley Additive exPlanations) framework to break down the "Black Box" and understand how features like location, size, and quality drive valuation.

| Aspect | Value |
| :--- | :--- |
| **Learning Type** | Supervised |
| **Model Used** | RandomForest Regressor |
| **Task Type** | Regression (Continuous values) |
| **Key Metric** | $R^2$ Score: ~0.86 |

---

## 🛠️ Tech Stack

* **Core:** `Python`, `Jupyter Notebook`
* **Data Science:** `Pandas`, `NumPy`
* **Machine Learning:** `Scikit-Learn` (GridSearchCV, RandomForest)
* **Explainability:** `SHAP`
* **Visualization:** `Matplotlib`, `Seaborn`

---

## 🚀 Workflow

### 1. Data Preprocessing
* Cleaned King County dataset by removing non-predictive features (`id`, `date`).
* Partitioned data into **70% Training** and **30% Testing** sets.

### 2. Model Training & Optimization
* Fine-tuned hyperparameters using `GridSearchCV`.
* **Optimized Parameters:** `max_depth: 20`, `n_estimators: 200`.

### 3. Model Interpretation (SHAP)
We leverage SHAP values to provide transparency:
* **Beeswarm Plot:** Shows the global impact of features (e.g., how `sqft_living` pushes prices up).
* **Waterfall Plot:** Explains individual predictions by showing the contribution of each attribute.
* **Force Plot:** Visualizes the "push and pull" of features on a single price point.

---

## 💻 Installation & Usage

### 1. Clone the repo
```bash
git clone [https://github.com/yourusername/house-price-shap.git](https://github.com/yourusername/house-price-shap.git)
cd house-price-shap
