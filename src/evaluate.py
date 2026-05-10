"""
evaluate.py
-----------
Evaluation metrics for Model A and Model B.
Run this script to generate a full evaluation report on the test set.

Usage:
    python src/evaluate.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix,
                             r2_score, mean_squared_error,
                             mean_absolute_error, classification_report)

# ── Paths ─────────────────────────────────────────────────────
PROCESSED_DIR = "data/processed"
MODEL_A_DIR   = "models/model_a/traditional"
MODEL_B_DIR   = "models/model_b/traditional"

# ── Load models ───────────────────────────────────────────────
def load_all_models():
    lr_model    = joblib.load(os.path.join(MODEL_A_DIR, "lr_model.pkl"))
    svm_model   = joblib.load(os.path.join(MODEL_A_DIR, "svm_model.pkl"))
    nb_model    = joblib.load(os.path.join(MODEL_A_DIR, "nb_model.pkl"))
    best_model  = joblib.load(os.path.join(MODEL_A_DIR, "best_model.pkl"))
    dist_lr     = joblib.load(os.path.join(MODEL_B_DIR, "distractor_lr.pkl"))
    dist_rf     = joblib.load(os.path.join(MODEL_B_DIR, "distractor_rf.pkl"))
    hint_scorer = joblib.load(os.path.join(MODEL_B_DIR, "hint_scorer.pkl"))
    return lr_model, svm_model, nb_model, best_model, dist_lr, dist_rf, hint_scorer

# ── Evaluate a classifier ─────────────────────────────────────
def evaluate_classifier(name, model, X_val, y_val):
    preds = model.predict(X_val)
    acc   = accuracy_score(y_val, preds)
    f1    = f1_score(y_val, preds, average="macro")
    prec  = precision_score(y_val, preds, average="macro")
    rec   = recall_score(y_val, preds, average="macro")
    cm    = confusion_matrix(y_val, preds)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Macro F1:  {f1:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  Confusion Matrix:\n{cm}")
    print(classification_report(y_val, preds))

    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}

# ── Main evaluation ───────────────────────────────────────────
if __name__ == "__main__":
    print("=== Full Evaluation Report ===\n")

    # Load validation features
    X_val  = joblib.load(os.path.join(PROCESSED_DIR, "X_val.pkl"))
    y_val  = joblib.load(os.path.join(PROCESSED_DIR, "y_val.pkl"))

    # Load models
    (lr_model, svm_model, nb_model,
     best_model, dist_lr, dist_rf, hint_scorer) = load_all_models()

    # ── Model A Evaluation ────────────────────
    print("\n" + "="*60)
    print("  MODEL A — ANSWER VERIFIER")
    print("="*60)

    results_a = {}
    results_a["Logistic Regression"] = evaluate_classifier(
        "Logistic Regression", lr_model, X_val, y_val)
    results_a["SVM"] = evaluate_classifier(
        "SVM", svm_model, X_val, y_val)

    # Naive Bayes needs non-negative features
    from scipy.sparse import csr_matrix
    X_val_nb = csr_matrix(X_val.toarray().clip(min=0))
    results_a["Naive Bayes"] = evaluate_classifier(
        "Naive Bayes", nb_model, X_val_nb, y_val)
    results_a["Ensemble"] = evaluate_classifier(
        "Ensemble (Best Model)", best_model, X_val, y_val)

    # Summary table
    print("\n" + "="*60)
    print(f"{'MODEL A SUMMARY':^60}")
    print("="*60)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print("-"*60)
    for name, metrics in results_a.items():
        print(f"{name:<25} {metrics['accuracy']:>10.4f} "
              f"{metrics['f1']:>8.4f} {metrics['precision']:>10.4f} "
              f"{metrics['recall']:>8.4f}")

    # ── Model B Evaluation ────────────────────
    print("\n" + "="*60)
    print("  MODEL B — DISTRACTOR RANKER & HINT SCORER")
    print("="*60)

    # Load distractor val data if available
    dist_val_path = os.path.join(PROCESSED_DIR, "dist_val.pkl")
    if os.path.exists(dist_val_path):
        dist_val = joblib.load(dist_val_path)
        features = ["sim_to_article", "sim_to_answer",
                    "option_length", "q_overlap"]
        X_d_val  = dist_val[features].values
        y_d_val  = dist_val["label"].values

        print("\n--- Distractor LR Ranker ---")
        evaluate_classifier("Distractor LR", dist_lr, X_d_val, y_d_val)

        print("\n--- Distractor RF Ranker ---")
        evaluate_classifier("Distractor RF", dist_rf, X_d_val, y_d_val)

    # Hint scorer evaluation
    hint_val_path = os.path.join(PROCESSED_DIR, "hint_val.pkl")
    if os.path.exists(hint_val_path):
        hint_val  = joblib.load(hint_val_path)
        hint_feat = ["keyword_overlap", "sentence_length", "position_score"]
        X_h_val   = hint_val[hint_feat].values
        y_h_val   = hint_val["relevance"].values
        preds_h   = hint_scorer.predict(X_h_val)

        print("\n--- Hint Scorer (Linear Regression) ---")
        print(f"  R² Score: {r2_score(y_h_val, preds_h):.4f}")
        print(f"  MSE:      {mean_squared_error(y_h_val, preds_h):.4f}")
        print(f"  MAE:      {mean_absolute_error(y_h_val, preds_h):.4f}")

    print("\n✅ Evaluation complete.")