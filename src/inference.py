"""
inference.py
------------
Unified inference API for Model A and Model B.
This module is used by the UI (app.py) to run predictions.

Usage:
    from src.inference import verify_answer, get_distractors, get_hints
"""

import re
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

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

# ── Load models ───────────────────────────────────────────────
def load_models():
    """Load all trained models and return them."""
    model       = joblib.load("models/model_a/traditional/best_model.pkl")
    vectorizer  = joblib.load("models/model_a/traditional/vectorizer.pkl")
    dist_lr     = joblib.load("models/model_b/traditional/distractor_lr.pkl")
    hint_scorer = joblib.load("models/model_b/traditional/hint_scorer.pkl")
    return model, vectorizer, dist_lr, hint_scorer

# ── Text cleaning ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

# ── Model A: Answer Verification ─────────────────────────────
def verify_answer(article, question, user_choice, correct_answer,
                  model, vectorizer):
    """
    Simple string match for fill-in-the-blank questions.
    Returns 1 if correct, 0 if incorrect.
    """
    return 1 if user_choice.strip().lower() == correct_answer.strip().lower() else 0

# ── Model A: Question Generation ─────────────────────────────
def generate_question(article):
    """
    Extract a meaningful sentence from the article,
    blank out a key word, return (question, answer).
    """
    import random
    sentences = [s.strip() for s in article.split(".")
                 if len(s.strip()) > 20]
    if not sentences:
        return None, None

    random.shuffle(sentences)
    for sent in sentences:
        words = sent.split()
        candidates = [
            (i, w.strip(".,!?"))
            for i, w in enumerate(words)
            if w.strip(".,!?").lower() not in STOP_WORDS
            and len(w.strip(".,!?")) > 4
            and w.strip(".,!?").isalpha()
        ]
        if not candidates:
            continue
        idx, answer = random.choice(candidates)
        question_words      = words.copy()
        question_words[idx] = "_____"
        question = "Fill in the blank: " + " ".join(question_words)
        return question, answer
    return None, None

# ── Model B: Distractor Generation ───────────────────────────
def get_distractors(article, question, correct_answer,
                    vectorizer, dist_lr, top_n=3):
    """
    Extract candidate words from the article and rank them
    using the trained distractor LR model.
    Returns top_n distractor words.
    """
    sentences = [s.strip() for s in article.split(".")
                 if len(s.strip()) > 10]

    art_vec = vectorizer.transform([clean_text(article[:500])])
    ans_vec = vectorizer.transform([clean_text(correct_answer)])
    q_words = set(clean_text(question).split())
    scored  = []

    for sent in sentences:
        sent_clean = clean_text(sent)
        if sent_clean == clean_text(correct_answer):
            continue
        s_vec          = vectorizer.transform([sent_clean])
        sim_to_article = cosine_similarity(s_vec, art_vec)[0][0]
        sim_to_answer  = cosine_similarity(s_vec, ans_vec)[0][0]
        option_length  = len(sent_clean.split())
        q_overlap      = len(set(sent_clean.split()) & q_words) / (len(q_words) + 1)
        features       = [[sim_to_article, sim_to_answer, option_length, q_overlap]]
        score          = dist_lr.predict_proba(features)[0][1]
        scored.append((score, sent[:80]))

    scored.sort(reverse=True)
    return [text for _, text in scored[:top_n]]

# ── Model B: Hint Generation ──────────────────────────────────
def get_hints(article, question, correct_answer, vectorizer):
    """
    Generate 3 graduated hints from vague to near-explicit.
    Uses cosine similarity and keyword overlap.
    """
    sentences = [s.strip() for s in article.split(".")
                 if len(s.strip()) > 10]
    if len(sentences) < 3:
        return ["No hints available"]

    answer_lower   = correct_answer.lower()
    question_words = set(clean_text(question).split()) - STOP_WORDS
    ans_vec        = vectorizer.transform([clean_text(correct_answer)])

    hint1, hint2, hint3 = None, None, None
    scored_for_hint2    = []

    for sent in sentences:
        sent_clean = clean_text(sent)
        sent_words = set(sent_clean.split())

        if answer_lower in sent.lower() and hint3 is None:
            hint3 = re.sub(re.escape(correct_answer), "[ ? ]",
                           sent, flags=re.IGNORECASE)

        if len(sent_words & question_words) > 0 and hint1 is None:
            hint1 = sent

        s_vec = vectorizer.transform([sent_clean])
        sim   = cosine_similarity(s_vec, ans_vec)[0][0]
        scored_for_hint2.append((sim, sent))

    scored_for_hint2.sort(reverse=True)
    for _, sent in scored_for_hint2:
        if sent != hint3:
            hint2 = sent
            break

    hint1 = hint1 or sentences[0]
    hint2 = hint2 or (sentences[1] if len(sentences) > 1 else sentences[0])
    hint3 = hint3 or sentences[-1]

    return [hint1, hint2, hint3]


if __name__ == "__main__":
    # Quick smoke test
    model, vectorizer, dist_lr, hint_scorer = load_models()
    article = ("Reading is one of the most valuable habits. "
               "It improves knowledge and vocabulary. "
               "Students who read daily perform better in school.")
    q, ans = generate_question(article)
    print(f"Question: {q}")
    print(f"Answer:   {ans}")
    distractors = get_distractors(article, q, ans, vectorizer, dist_lr)
    print(f"Distractors: {distractors}")
    hints = get_hints(article, q, ans, vectorizer)
    print(f"Hints: {hints}")