"""
preprocessing.py
----------------
RACE Dataset loading, cleaning, and feature engineering.
Run this script first before training any models.

Usage:
    python src/preprocessing.py
"""

import pandas as pd
import numpy as np
import re
import os
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

# ── Paths ─────────────────────────────────────────────────────
RAW_DIR       = "data/raw"
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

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

# ── Text cleaning ─────────────────────────────────────────────
def clean_text(text):
    """Lowercase, remove punctuation and extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

# ── Load RACE dataset ─────────────────────────────────────────
def load_race(split="train"):
    """Load a RACE split (train/val/test) from data/raw/."""
    path = os.path.join(RAW_DIR, f"{split}.csv")
    df   = pd.read_csv(path)
    print(f"Loaded {split}: {df.shape[0]} rows, columns: {list(df.columns)}")
    return df

# ── Build binary labels ───────────────────────────────────────
def build_labels(df):
    """
    For each row, create 4 sub-rows:
      - One correct option  → label = 1
      - Three wrong options → label = 0
    Returns a new DataFrame with columns:
      combined_text, label
    """
    rows = []
    for _, row in df.iterrows():
        article  = clean_text(row["article"])
        question = clean_text(row["question"])
        answer   = row["answer"]          # 'A', 'B', 'C', or 'D'

        for opt in ["A", "B", "C", "D"]:
            option_text = clean_text(str(row[opt]))
            # Repeat article twice to give it more weight
            combined = f"{article} {article} {question} {option_text}"
            label    = 1 if opt == answer else 0
            rows.append({"combined_text": combined, "label": label})

    result = pd.DataFrame(rows)
    print(f"Built label dataframe: {result.shape}, "
          f"positive rate: {result['label'].mean():.3f}")
    return result

# ── Balance classes ───────────────────────────────────────────
def balance(df, n_per_class=5000):
    """Undersample majority class to balance dataset."""
    pos = df[df["label"] == 1].sample(n_per_class, random_state=42)
    neg = df[df["label"] == 0].sample(n_per_class, random_state=42)
    balanced = pd.concat([pos, neg]).sample(frac=1, random_state=42)
    print(f"Balanced dataset: {balanced.shape}")
    return balanced

# ── Vectorize + cosine feature ────────────────────────────────
def build_features(df, vectorizer=None, fit=True):
    """
    Convert combined_text to One-Hot (CountVectorizer) bag-of-words
    features, then append one cosine similarity feature.
    Returns: X (sparse matrix), y (array), fitted vectorizer
    """
    texts = df["combined_text"].tolist()

    if fit:
        vectorizer = CountVectorizer(
            max_features = 5000,
            stop_words   = "english"
        )
        bow = vectorizer.fit_transform(texts)
    else:
        bow = vectorizer.transform(texts)

    # Cosine similarity between article and option
    # (approximated by comparing first 500 chars to last 50 chars of combined)
    sims = []
    for text in texts:
        parts   = text.split()
        half    = len(parts) // 2
        art_vec = vectorizer.transform([" ".join(parts[:half])])
        opt_vec = vectorizer.transform([" ".join(parts[half:])])
        sim     = cosine_similarity(art_vec, opt_vec)[0][0]
        sims.append(sim)

    sim_feat = csr_matrix(np.array(sims).reshape(-1, 1))
    X = hstack([bow, sim_feat])
    y = df["label"].values

    print(f"Feature matrix shape: {X.shape}")
    return X, y, vectorizer

# ── Main pipeline ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=== RACE Preprocessing Pipeline ===\n")

    # Load
    train_df = load_race("train")
    val_df   = load_race("val")

    # Subsample for speed (use first 10000 rows)
    train_df = train_df.head(10000)

    # Build labels
    train_labels = build_labels(train_df)
    val_labels   = build_labels(val_df.head(2000))

    # Balance
    train_balanced = balance(train_labels, n_per_class=5000)

    # Build features
    X_train, y_train, vectorizer = build_features(train_balanced, fit=True)
    X_val,   y_val,   _          = build_features(val_labels, vectorizer, fit=False)

    # Save
    joblib.dump(vectorizer, os.path.join(PROCESSED_DIR, "vectorizer.pkl"))
    joblib.dump(X_train,    os.path.join(PROCESSED_DIR, "X_train.pkl"))
    joblib.dump(y_train,    os.path.join(PROCESSED_DIR, "y_train.pkl"))
    joblib.dump(X_val,      os.path.join(PROCESSED_DIR, "X_val.pkl"))
    joblib.dump(y_val,      os.path.join(PROCESSED_DIR, "y_val.pkl"))

    print("\n✅ Preprocessing complete. Files saved to data/processed/")