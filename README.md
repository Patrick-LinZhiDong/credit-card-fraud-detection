# Credit Card Fraud Detection (Machine Learning)

A practical machine learning project for detecting fraudulent credit card transactions under a **highly imbalanced class distribution**.  
This repo includes an end-to-end notebook workflow: preprocessing, imbalance handling (undersampling), model training, and evaluation with metrics focusing on **Recall**.

---

## What This Project Covers

- Exploratory analysis of label imbalance (fraud is rare)
- Data preprocessing and train/test split
- Handling imbalance with **undersampling**
- Models:
  - Logistic Regression (with K-Fold cross validation for hyperparameter selection)
  - Random Forest baseline
- Evaluation:
  - Confusion Matrix
  - Classification Report
  - Recall-focused comparison (important for fraud detection)

---

## Files

- `notebooks/Untitled13.ipynb`  
  Main implementation notebook (training + evaluation).
- `report/机器学习项目实战之信用卡欺诈检测.pdf`  
  Project write-up (method + experiments + discussion).

---

## Dataset

This repo does **NOT** include the raw dataset.

In the notebook, the dataset is loaded from a local CSV (e.g. `3.csv`).  
To run the notebook, place your dataset locally and update the path in the notebook, for example:

```python
import pandas as pd
data = pd.read_csv("data/3.csv")

If you are using a public dataset (e.g. the Kaggle credit card fraud dataset), please download it from the official source and keep it outside this repository.

How to Run

Install dependencies:

pip install -r requirements.txt

Start Jupyter:

jupyter notebook

Open notebooks/Untitled13.ipynb and run cells from top to bottom.

Notes on Metrics

Accuracy can be misleading for highly imbalanced datasets.
This project emphasizes Recall, because missing fraud cases (false negatives) can be costly in practice.