"""Evaluate baseline and tuned models on the held-out test set."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from preprocess import ROOT, load_clean_data, split_data

MODEL_DIR = ROOT / "outputs" / "models"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
NAMES = ["KNN", "Logistic Regression", "Random Forest"]


def main():
    df = load_clean_data()
    _, X_test, _, y_test = split_data(df)

    rows, tuned_models = [], {}
    for name in NAMES:
        safe = name.lower().replace(" ", "_")
        for setting in ["baseline", "tuned"]:
            model = joblib.load(MODEL_DIR / f"{safe}_{setting}.joblib")
            pred = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            rows.append({
                "Model": name, "Setting": setting,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred),
                "F1": f1_score(y_test, pred),
                "ROC-AUC": roc_auc_score(y_test, proba),
            })
            if setting == "tuned":
                tuned_models[name] = (model, pred, proba)

    results = pd.DataFrame(rows).round(4)
    results.to_csv(ROOT / "outputs" / "results.csv", index=False)
    print(results.to_string(index=False))

    # Confusion matrices (tuned models)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, NAMES):
        _, pred, _ = tuned_models[name]
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["No churn", "Churn"], cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_confusion_matrices.png", dpi=150)
    plt.close()

    # ROC curves (tuned models)
    plt.figure(figsize=(6, 5))
    for name in NAMES:
        _, _, proba = tuned_models[name]
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves (tuned models)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_roc_curves.png", dpi=150)
    plt.close()

    # Feature importance (Random Forest) and coefficients (Logistic Regression)
    for name, key in [("Random Forest", "feature_importances_"), ("Logistic Regression", "coef_")]:
        model = tuned_models[name][0]
        feats = model.named_steps["prep"].get_feature_names_out()
        clf = model.named_steps["clf"]
        vals = getattr(clf, key)
        vals = vals.ravel()
        order = np.argsort(np.abs(vals))[::-1][:10]
        plt.figure(figsize=(8, 5))
        plt.barh([feats[i] for i in order][::-1], vals[order][::-1])
        plt.title(f"Top 10 features: {name}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"08_top_features_{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close()
        print(f"\nTop features ({name}):")
        for i in order:
            print(f"  {feats[i]}: {vals[i]:.4f}")


if __name__ == "__main__":
    main()
