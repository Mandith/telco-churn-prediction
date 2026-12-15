"""Task 2: train baseline and tuned KNN, Logistic Regression and Random Forest."""
import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from preprocess import RANDOM_STATE, ROOT, build_preprocessor, load_clean_data, split_data

MODEL_DIR = ROOT / "outputs" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Models and their hyperparameter grids
MODELS = {
    "KNN": (
        KNeighborsClassifier(),
        {
            "clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        },
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
        {
            "clf__C": [0.01, 0.1, 1, 10, 100],
            "clf__penalty": ["l1", "l2"],
            "clf__class_weight": [None, "balanced"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [None, 5, 10, 20],
            "clf__min_samples_leaf": [1, 2, 5],
            "clf__class_weight": [None, "balanced"],
        },
    ),
}


def main():
    df = load_clean_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summary = {}

    for name, (estimator, grid) in MODELS.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("clf", estimator)])

        # Baseline: default hyperparameters
        baseline = pipe.fit(X_train, y_train)

        # Tuned: grid search with 5-fold stratified CV, optimising F1 for churners.
        # F1 is used because the classes are imbalanced (accuracy is misleading).
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)

        print(f"\n{name}")
        print(f"  Best params : {search.best_params_}")
        print(f"  Best CV F1  : {search.best_score_:.4f}")

        summary[name] = {
            "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
            "best_cv_f1": round(search.best_score_, 4),
        }
        safe = name.lower().replace(" ", "_")
        joblib.dump(baseline, MODEL_DIR / f"{safe}_baseline.joblib")
        joblib.dump(search.best_estimator_, MODEL_DIR / f"{safe}_tuned.joblib")

    (ROOT / "outputs" / "tuning_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nModels saved to", MODEL_DIR)


if __name__ == "__main__":
    main()
