"""
model_a_train.py
----------------
Train Model A: Answer Verifier using Traditional ML models.
Models trained: Logistic Regression, SVM, Naive Bayes, Ensemble (Soft Voting)
Also runs K-Means clustering (unsupervised).

Usage:
    python src/model_a_train.py
"""

import os
import joblib
import numpy as np
from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import LinearSVC
from sklearn.naive_bayes     import MultinomialNB
from sklearn.ensemble        import VotingClassifier
from sklearn.cluster         import KMeans
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.metrics         import (accuracy_score, f1_score,
                                     classification_report,
                                     silhouette_score)

# ── Paths ─────────────────────────────────────────────────────
PROCESSED_DIR  = "data/processed"
MODEL_A_DIR    = "models/model_a/traditional"
os.makedirs(MODEL_A_DIR, exist_ok=True)

# ── Load preprocessed features ────────────────────────────────
def load_features():
    X_train = joblib.load(os.path.join(PROCESSED_DIR, "X_train.pkl"))
    y_train = joblib.load(os.path.join(PROCESSED_DIR, "y_train.pkl"))
    X_val   = joblib.load(os.path.join(PROCESSED_DIR, "X_val.pkl"))
    y_val   = joblib.load(os.path.join(PROCESSED_DIR, "y_val.pkl"))
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}")
    return X_train, y_train, X_val, y_val

# ── Train and evaluate a single model ─────────────────────────
def train_evaluate(name, model, X_train, y_train, X_val, y_val):
    print(f"\n=== {name} ===")
    model.fit(X_train, y_train)
    preds    = model.predict(X_val)
    acc      = accuracy_score(y_val, preds)
    f1       = f1_score(y_val, preds, average="macro")
    print(f"Accuracy: {acc:.4f}  |  Macro F1: {f1:.4f}")
    print(classification_report(y_val, preds))
    return model, acc, f1

# ── Main training pipeline ────────────────────────────────────
if __name__ == "__main__":
    print("=== Model A Training Pipeline ===\n")

    X_train, y_train, X_val, y_val = load_features()

    results = {}

    # ── Logistic Regression ───────────────────
    lr_model, acc, f1 = train_evaluate(
        "Logistic Regression",
        LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        X_train, y_train, X_val, y_val
    )
    results["Logistic Regression"] = (acc, f1)
    joblib.dump(lr_model, os.path.join(MODEL_A_DIR, "lr_model.pkl"))

    # ── SVM ───────────────────────────────────
    # Wrap in CalibratedClassifierCV for probability estimates
    svm_base = LinearSVC(max_iter=2000, C=1.0, random_state=42)
    svm_model = CalibratedClassifierCV(svm_base)
    svm_model, acc, f1 = train_evaluate(
        "SVM (LinearSVC)",
        svm_model,
        X_train, y_train, X_val, y_val
    )
    results["SVM"] = (acc, f1)
    joblib.dump(svm_model, os.path.join(MODEL_A_DIR, "svm_model.pkl"))

    # ── Naive Bayes ───────────────────────────
    # MultinomialNB requires non-negative features
    # Convert sparse matrix to absolute values
    from scipy.sparse import csr_matrix
    X_train_nb = csr_matrix(X_train.toarray().clip(min=0))
    X_val_nb   = csr_matrix(X_val.toarray().clip(min=0))
    nb_model, acc, f1 = train_evaluate(
        "Naive Bayes",
        MultinomialNB(alpha=1.0),
        X_train_nb, y_train, X_val_nb, y_val
    )
    results["Naive Bayes"] = (acc, f1)
    joblib.dump(nb_model, os.path.join(MODEL_A_DIR, "nb_model.pkl"))

    # ── Ensemble (Soft Voting — LR + SVM) ────
    # Only use best 2 models to avoid NB dragging score down
    ensemble = VotingClassifier(
        estimators=[
            ("lr",  lr_model),
            ("svm", svm_model),
        ],
        voting="soft"
    )
    ensemble, acc, f1 = train_evaluate(
        "Ensemble (LR + SVM Soft Voting)",
        ensemble,
        X_train, y_train, X_val, y_val
    )
    results["Ensemble"] = (acc, f1)
    joblib.dump(ensemble, os.path.join(MODEL_A_DIR, "best_model.pkl"))

    # ── K-Means Clustering (Unsupervised) ────
    print("\n=== K-Means Clustering ===")
    # Use a small sample for speed
    sample_size = min(2000, X_train.shape[0])
    X_sample    = X_train[:sample_size]
    kmeans      = KMeans(n_clusters=2, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_sample)
    sil_score   = silhouette_score(X_sample, cluster_labels, sample_size=500)
    print(f"Silhouette Score: {sil_score:.4f}")
    print("(Anything above 0.05 is acceptable for text data)")
    joblib.dump(kmeans, os.path.join(MODEL_A_DIR, "kmeans.pkl"))

    # ── Summary ───────────────────────────────
    print("\n" + "="*50)
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10}")
    print("="*50)
    for name, (acc, f1) in results.items():
        print(f"{name:<25} {acc:>10.4f} {f1:>10.4f}")
    print("="*50)

    best = max(results, key=lambda k: results[k][1])
    print(f"\n🏆 Best Model: {best} (Macro F1 = {results[best][1]:.4f})")
    print("\n✅ All Model A files saved to models/model_a/traditional/")