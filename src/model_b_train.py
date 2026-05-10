"""
model_b_train.py
----------------
Train Model B: Distractor Ranker and Hint Scorer.
Models trained:
  - Logistic Regression distractor ranker
  - Random Forest distractor ranker
  - Linear Regression hint scorer

Usage:
    python src/model_b_train.py
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model  import LogisticRegression, LinearRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import (accuracy_score, precision_score,
                                   recall_score, f1_score,
                                   confusion_matrix, r2_score,
                                   mean_squared_error, mean_absolute_error)
from sklearn.metrics.pairwise import cosine_similarity

# ── Paths ─────────────────────────────────────────────────────
RAW_DIR    = "data/raw"
MODEL_B_DIR = "models/model_b/traditional"
os.makedirs(MODEL_B_DIR, exist_ok=True)

# ── Stop words ────────────────────────────────────────────────
STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","need","dare","ought",
    "used","and","but","or","nor","for","yet","so","in","on",
    "at","to","of","by","with","from","that","this","these",
    "those","it","its","he","she","they","we","you","i","me",
    "him","her","them","us","my","your","his","our","their",
    "what","which","who","when","where","why","how","not","no",
    "up","out","about","into","than","then","also","as","if"
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

# ── Build distractor dataset ──────────────────────────────────
def build_distractor_dataset(df, vectorizer):
    """
    For each row build features for each answer option:
      - cosine similarity to article
      - cosine similarity to correct answer
      - option length
      - question word overlap
    Label = 1 if option is correct, 0 if distractor.
    """
    rows = []
    for _, row in df.iterrows():
        article  = clean_text(row["article"])
        question = clean_text(row["question"])
        answer   = row["answer"]
        q_words  = set(question.split())

        art_vec = vectorizer.transform([article[:500]])
        ans_text = clean_text(str(row[answer]))
        ans_vec  = vectorizer.transform([ans_text])

        for opt in ["A", "B", "C", "D"]:
            opt_text  = clean_text(str(row[opt]))
            opt_vec   = vectorizer.transform([opt_text])

            sim_art   = cosine_similarity(opt_vec, art_vec)[0][0]
            sim_ans   = cosine_similarity(opt_vec, ans_vec)[0][0]
            opt_len   = len(opt_text.split())
            q_overlap = len(set(opt_text.split()) & q_words) / (len(q_words) + 1)
            label     = 1 if opt == answer else 0

            rows.append({
                "sim_to_article": sim_art,
                "sim_to_answer":  sim_ans,
                "option_length":  opt_len,
                "q_overlap":      q_overlap,
                "label":          label
            })

    return pd.DataFrame(rows)

# ── Build hint dataset ────────────────────────────────────────
def build_hint_dataset(df, vectorizer):
    """
    For each sentence in each article compute:
      - keyword overlap with question
      - sentence length
      - position score (earlier = higher)
    Label = relevance score (cosine similarity to correct answer).
    """
    rows = []
    for _, row in df.iterrows():
        article   = row["article"]
        question  = clean_text(row["question"])
        answer    = clean_text(str(row[row["answer"]]))
        sentences = [s.strip() for s in article.split(".") if len(s.strip()) > 5]
        q_words   = set(question.split()) - STOP_WORDS
        ans_vec   = vectorizer.transform([answer])
        n         = len(sentences)

        for i, sent in enumerate(sentences):
            sent_clean = clean_text(sent)
            sent_words = set(sent_clean.split())
            kw_overlap = len(sent_words & q_words) / (len(q_words) + 1)
            sent_len   = len(sent_clean.split())
            pos_score  = 1 - (i / n)
            s_vec      = vectorizer.transform([sent_clean])
            relevance  = cosine_similarity(s_vec, ans_vec)[0][0]

            rows.append({
                "keyword_overlap": kw_overlap,
                "sentence_length": sent_len,
                "position_score":  pos_score,
                "relevance":       relevance
            })

    return pd.DataFrame(rows)

# ── Main training pipeline ────────────────────────────────────
if __name__ == "__main__":
    print("=== Model B Training Pipeline ===\n")

    # Load vectorizer from Model A
    vectorizer = joblib.load("models/model_a/traditional/vectorizer.pkl")

    # Load data
    train_df = pd.read_csv(os.path.join(RAW_DIR, "train.csv")).head(3000)
    val_df   = pd.read_csv(os.path.join(RAW_DIR, "val.csv")).head(600)

    # ── Distractor Ranker ─────────────────────
    print("⏳ Building distractor dataset...")
    dist_train = build_distractor_dataset(train_df, vectorizer)
    dist_val   = build_distractor_dataset(val_df,   vectorizer)
    print(f"✅ Distractor dataset: {dist_train.shape}")

    features = ["sim_to_article", "sim_to_answer", "option_length", "q_overlap"]
    X_d_train = dist_train[features].values
    y_d_train = dist_train["label"].values
    X_d_val   = dist_val[features].values
    y_d_val   = dist_val["label"].values

    # Balance distractor dataset
    from sklearn.utils import resample
    pos = dist_train[dist_train["label"] == 1]
    neg = dist_train[dist_train["label"] == 0].sample(len(pos), random_state=42)
    balanced = pd.concat([pos, neg]).sample(frac=1, random_state=42)
    X_bal = balanced[features].values
    y_bal = balanced["label"].values

    # LR Distractor Ranker
    print("\n=== Distractor Ranker (Logistic Regression) ===")
    dist_lr = LogisticRegression(max_iter=500, random_state=42)
    dist_lr.fit(X_bal, y_bal)
    preds = dist_lr.predict(X_d_val)
    print(f"Accuracy:  {accuracy_score(y_d_val, preds):.4f}")
    print(f"Precision: {precision_score(y_d_val, preds):.4f}")
    print(f"Recall:    {recall_score(y_d_val, preds):.4f}")
    print(f"Macro F1:  {f1_score(y_d_val, preds, average='macro'):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_d_val, preds)}")
    joblib.dump(dist_lr, os.path.join(MODEL_B_DIR, "distractor_lr.pkl"))

    # RF Distractor Ranker
    print("\n=== Distractor Ranker (Random Forest) ===")
    dist_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    dist_rf.fit(X_bal, y_bal)
    preds_rf = dist_rf.predict(X_d_val)
    print(f"Accuracy:  {accuracy_score(y_d_val, preds_rf):.4f}")
    print(f"Precision: {precision_score(y_d_val, preds_rf):.4f}")
    print(f"Recall:    {recall_score(y_d_val, preds_rf):.4f}")
    print(f"Macro F1:  {f1_score(y_d_val, preds_rf, average='macro'):.4f}")
    joblib.dump(dist_rf, os.path.join(MODEL_B_DIR, "distractor_rf.pkl"))

    # ── Hint Scorer ───────────────────────────
    print("\n⏳ Building hint dataset...")
    hint_train = build_hint_dataset(train_df, vectorizer)
    hint_val   = build_hint_dataset(val_df,   vectorizer)
    print(f"✅ Hint dataset: {hint_train.shape}")

    hint_features = ["keyword_overlap", "sentence_length", "position_score"]
    X_h_train = hint_train[hint_features].values
    y_h_train = hint_train["relevance"].values
    X_h_val   = hint_val[hint_features].values
    y_h_val   = hint_val["relevance"].values

    print("\n=== Hint Scorer (Linear Regression) ===")
    hint_scorer = LinearRegression()
    hint_scorer.fit(X_h_train, y_h_train)
    preds_h = hint_scorer.predict(X_h_val)
    print(f"R² Score: {r2_score(y_h_val, preds_h):.4f}")
    print(f"MSE:      {mean_squared_error(y_h_val, preds_h):.4f}")
    print(f"MAE:      {mean_absolute_error(y_h_val, preds_h):.4f}")
    joblib.dump(hint_scorer, os.path.join(MODEL_B_DIR, "hint_scorer.pkl"))

    print("\n✅ All Model B files saved to models/model_b/traditional/")