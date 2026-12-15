# Telco Customer Churn Prediction (CM2604 Machine Learning)

Binary classification of customer churn using KNN, Logistic Regression and Random Forest.

## Setup
```bash
pip install -r requirements.txt
```
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle ("Telco Customer Churn")
and place it in the `data/` folder.

## Run (from the project root)
```bash
python src/eda.py            # Task 1: exploratory data analysis
python src/train_models.py   # Task 2: baseline + tuned models
python src/evaluate.py       # Task 2: test-set evaluation
```
Results are written to `outputs/` (figures, `results.csv`, `tuning_summary.json`).

## Structure
- `src/preprocess.py` cleaning, encoding, scaling, stratified split
- `src/eda.py` EDA plots and summary statistics
- `src/train_models.py` pipelines, GridSearchCV tuning
- `src/evaluate.py` metrics, confusion matrices, ROC curves, feature importance
