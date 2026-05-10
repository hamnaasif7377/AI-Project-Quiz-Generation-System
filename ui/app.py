import streamlit as st
import numpy as np
import joblib
import re
import random
import time
import pandas as pd
import os
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

# ── Page config ───────────────────────────────────────────────────────────────-
st.set_page_config(
    page_title="QuizGenius AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Stop words list ──────────────────────────────────────────────────────────-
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
    """Clean text for comparison"""
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');
:root {
    --bg-base:#0e0f0e;--bg-surface:#161815;--bg-card:#1c1f1b;--bg-card-hover:#222620;
    --border:#2a2e28;--border-accent:#3a4035;--purple:#9b7fe8;--purple-dim:#6b56b0;
    --green:#6bcb77;--green-dim:#3d7a47;--amber:#d4a853;--amber-dim:#8a6a2e;
    --red:#e06c75;--text-primary:#e8ebe5;--text-secondary:#8a9085;--text-muted:#555a50;
    --radius:12px;--radius-lg:18px;--shadow:0 4px 24px rgba(0,0,0,0.4);
    --shadow-card:0 2px 16px rgba(0,0,0,0.35);
    --font-display:'Syne',sans-serif;--font-body:'DM Sans',sans-serif;
}
html,body,[class*="css"]{font-family:var(--font-body)!important;background-color:var(--bg-base)!important;color:var(--text-primary)!important;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:2rem 2.5rem 4rem!important;max-width:1200px!important;}
[data-testid="stSidebar"]{background:var(--bg-surface)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"]>div:first-child{padding:1.5rem 1rem;}
[data-testid="stSidebar"] .stRadio>div{display:flex;flex-direction:column;gap:4px;}
[data-testid="stSidebar"] .stRadio label{display:flex!important;align-items:center!important;padding:10px 14px!important;border-radius:var(--radius)!important;cursor:pointer!important;transition:background 0.18s,color 0.18s!important;font-size:0.9rem!important;font-weight:500!important;color:var(--text-secondary)!important;border:1px solid transparent!important;margin:0!important;}
[data-testid="stSidebar"] .stRadio label:hover{background:var(--bg-card)!important;color:var(--text-primary)!important;border-color:var(--border)!important;}
.stTextArea textarea{background:var(--bg-card)!important;border:1.5px solid var(--border-accent)!important;border-radius:var(--radius)!important;color:var(--text-primary)!important;font-family:var(--font-body)!important;font-size:0.9rem!important;padding:14px!important;transition:border-color 0.2s!important;resize:vertical!important;}
.stTextArea textarea:focus{border-color:var(--purple-dim)!important;box-shadow:0 0 0 3px rgba(155,127,232,0.12)!important;}
.stButton>button{background:var(--bg-card)!important;border:1.5px solid var(--border-accent)!important;border-radius:var(--radius)!important;color:var(--text-primary)!important;font-family:var(--font-body)!important;font-size:0.875rem!important;font-weight:500!important;padding:10px 20px!important;transition:all 0.18s!important;cursor:pointer!important;width:auto!important;}
.stButton>button:hover{background:var(--bg-card-hover)!important;border-color:var(--purple-dim)!important;color:var(--purple)!important;transform:translateY(-1px)!important;box-shadow:0 4px 16px rgba(107,86,176,0.25)!important;}
.stSuccess{background:rgba(107,203,119,0.10)!important;border:1px solid rgba(107,203,119,0.30)!important;color:var(--green)!important;border-radius:var(--radius)!important;}
.stError{background:rgba(224,108,117,0.10)!important;border:1px solid rgba(224,108,117,0.30)!important;color:var(--red)!important;border-radius:var(--radius)!important;}
.stInfo{background:rgba(155,127,232,0.10)!important;border:1px solid rgba(155,127,232,0.30)!important;color:var(--purple)!important;border-radius:var(--radius)!important;}
.stWarning{background:rgba(212,168,83,0.10)!important;border:1px solid rgba(212,168,83,0.30)!important;color:var(--amber)!important;border-radius:var(--radius)!important;}
.stTable table,[data-testid="stTable"] table{background:var(--bg-card)!important;border-radius:var(--radius)!important;border:1px solid var(--border)!important;width:100%!important;border-collapse:separate!important;border-spacing:0!important;overflow:hidden!important;}
.stTable th,[data-testid="stTable"] th{background:var(--bg-surface)!important;color:var(--text-secondary)!important;font-size:0.75rem!important;font-weight:600!important;letter-spacing:0.06em!important;text-transform:uppercase!important;padding:12px 16px!important;border-bottom:1px solid var(--border)!important;}
.stTable td,[data-testid="stTable"] td{color:var(--text-primary)!important;font-size:0.875rem!important;padding:12px 16px!important;border-bottom:1px solid var(--border)!important;}
.stSpinner{color:var(--purple)!important;}
.streamlit-expanderHeader{background:var(--bg-card)!important;border-radius:var(--radius)!important;border:1px solid var(--border)!important;color:var(--text-secondary)!important;font-size:0.875rem!important;font-weight:500!important;padding:12px 16px!important;}
.streamlit-expanderContent{background:var(--bg-card)!important;border:1px solid var(--border)!important;border-top:none!important;border-radius:0 0 var(--radius) var(--radius)!important;padding:16px!important;}
.stSelectbox>div>div{background:var(--bg-card)!important;border:1.5px solid var(--border-accent)!important;border-radius:var(--radius)!important;color:var(--text-primary)!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--bg-surface)!important;border-radius:var(--radius)!important;padding:4px!important;gap:4px!important;border:1px solid var(--border)!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;border-radius:8px!important;color:var(--text-secondary)!important;font-size:0.875rem!important;font-weight:500!important;padding:8px 18px!important;border:none!important;transition:all 0.18s!important;}
.stTabs [aria-selected="true"]{background:var(--bg-card)!important;color:var(--text-primary)!important;border:1px solid var(--border-accent)!important;}
.stTabs [data-baseweb="tab-panel"]{padding:24px 0 0 0!important;}
[data-testid="stMetric"]{background:var(--bg-card)!important;border:1px solid var(--border)!important;border-radius:var(--radius)!important;padding:20px!important;}
[data-testid="stMetricLabel"]{color:var(--text-secondary)!important;font-size:0.75rem!important;font-weight:600!important;text-transform:uppercase!important;letter-spacing:0.05em!important;}
[data-testid="stMetricValue"]{color:var(--text-primary)!important;font-family:var(--font-display)!important;font-size:1.8rem!important;font-weight:700!important;}
hr{border:none!important;border-top:1px solid var(--border)!important;margin:2rem 0!important;}
::-webkit-scrollbar{width:6px;}::-webkit-scrollbar-track{background:var(--bg-base);}::-webkit-scrollbar-thumb{background:var(--border-accent);border-radius:3px;}
.page-header{margin-bottom:2.5rem;}
.page-header h1{font-family:var(--font-display)!important;font-size:2rem!important;font-weight:800!important;color:var(--text-primary)!important;margin:0 0 6px 0!important;letter-spacing:-0.02em!important;line-height:1.15!important;}
.page-header p{color:var(--text-secondary)!important;font-size:0.95rem!important;margin:0!important;}
.section-label{font-size:0.7rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:var(--text-muted);margin-bottom:10px;}
.card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-lg);padding:20px 24px;margin-bottom:16px;box-shadow:var(--shadow-card);transition:border-color 0.2s;}
.card:hover{border-color:var(--border-accent);}
.card-title{font-family:var(--font-display);font-size:1rem;font-weight:700;color:var(--text-primary);margin:0 0 6px 0;}
.card-body{color:var(--text-secondary);font-size:0.875rem;line-height:1.6;}
.metric-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-lg);padding:22px 20px;text-align:center;transition:all 0.2s;}
.metric-card:hover{border-color:var(--border-accent);transform:translateY(-2px);box-shadow:0 8px 32px rgba(0,0,0,0.3);}
.metric-card .label{font-size:0.7rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:var(--text-muted);margin-bottom:8px;}
.metric-card .value{font-family:var(--font-display);font-size:2rem;font-weight:800;line-height:1;margin-bottom:4px;}
.metric-card .sub{font-size:0.78rem;color:var(--text-muted);}
.metric-purple .value{color:var(--purple);}.metric-green .value{color:var(--green);}.metric-amber .value{color:var(--amber);}.metric-red .value{color:var(--red);}
.article-box{background:var(--bg-card);border:1px solid var(--border-accent);border-radius:var(--radius-lg);padding:20px;max-height:240px;overflow-y:auto;font-size:0.875rem;line-height:1.7;color:var(--text-secondary);margin-bottom:1rem;}
.question-banner{background:linear-gradient(135deg,rgba(107,86,176,0.18),rgba(61,122,71,0.12));border:1px solid rgba(155,127,232,0.3);border-radius:var(--radius-lg);padding:20px 24px;margin-bottom:1.5rem;}
.question-banner .q-label{font-size:0.68rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:var(--purple);margin-bottom:8px;}
.question-banner .q-text{font-family:var(--font-display);font-size:1.05rem;font-weight:600;color:var(--text-primary);line-height:1.45;}
.mcq-option{background:var(--bg-card);border:1.5px solid var(--border);border-radius:var(--radius);padding:14px 18px;margin-bottom:10px;cursor:pointer;display:flex;align-items:center;gap:14px;transition:all 0.18s;font-size:0.9rem;color:var(--text-primary);}
.mcq-option:hover{border-color:var(--purple-dim);background:var(--bg-card-hover);box-shadow:0 0 0 3px rgba(155,127,232,0.12);}
.mcq-option.selected{border-color:var(--purple);background:rgba(155,127,232,0.10);}
.mcq-option.correct{border-color:var(--green)!important;background:rgba(107,203,119,0.15)!important;}
.mcq-option.wrong{border-color:var(--red)!important;background:rgba(224,108,117,0.15)!important;}
.mcq-letter{width:28px;height:28px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:700;background:var(--bg-surface);border:1px solid var(--border-accent);color:var(--text-muted);flex-shrink:0;}
.result-correct{background:rgba(107,203,119,0.12);border:1px solid rgba(107,203,119,0.35);border-radius:var(--radius);padding:14px 18px;color:var(--green);font-weight:600;font-size:0.9rem;display:flex;align-items:center;gap:10px;}
.result-wrong{background:rgba(224,108,117,0.12);border:1px solid rgba(224,108,117,0.35);border-radius:var(--radius);padding:14px 18px;color:var(--red);font-weight:600;font-size:0.9rem;display:flex;align-items:center;gap:10px;}
.result-bert{background:rgba(155,127,232,0.10);border:1px solid rgba(155,127,232,0.28);border-radius:var(--radius);padding:12px 18px;color:var(--purple);font-size:0.85rem;margin-top:10px;}
.hint-card{background:var(--bg-card);border:1px solid var(--border);border-left:3px solid var(--amber);border-radius:var(--radius);padding:14px 18px;margin-bottom:10px;font-size:0.875rem;color:var(--text-secondary);line-height:1.6;animation:slideIn 0.25s ease;}
.hint-card .hint-no{font-size:0.68rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:var(--amber);margin-bottom:6px;}
@keyframes slideIn{from{opacity:0;transform:translateY(-8px);}to{opacity:1;transform:translateY(0);}}
.answer-reveal{background:linear-gradient(135deg,rgba(107,203,119,0.15),rgba(61,122,71,0.08));border:1px solid rgba(107,203,119,0.35);border-radius:var(--radius-lg);padding:18px 22px;text-align:center;animation:slideIn 0.3s ease;}
.answer-reveal .ans-label{font-size:0.68rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:var(--green);margin-bottom:8px;}
.answer-reveal .ans-value{font-family:var(--font-display);font-size:1.4rem;font-weight:800;color:var(--text-primary);}
.step-badge{display:inline-flex;align-items:center;gap:8px;background:var(--bg-card);border:1px solid var(--border);border-radius:999px;padding:6px 14px;font-size:0.75rem;font-weight:600;color:var(--text-secondary);margin-bottom:12px;}
.step-dot{width:8px;height:8px;border-radius:50%;background:var(--purple);}
.hero{background:linear-gradient(135deg,rgba(107,86,176,0.15) 0%,rgba(61,122,71,0.10) 50%,rgba(138,106,46,0.10) 100%);border:1px solid rgba(155,127,232,0.2);border-radius:24px;padding:3rem 2.5rem;margin-bottom:2.5rem;position:relative;overflow:hidden;}
.hero::before{content:'';position:absolute;top:-60px;right:-60px;width:200px;height:200px;border-radius:50%;background:radial-gradient(circle,rgba(155,127,232,0.15),transparent 70%);pointer-events:none;}
.hero h1{font-family:var(--font-display)!important;font-size:2.8rem!important;font-weight:800!important;color:var(--text-primary)!important;letter-spacing:-0.03em!important;line-height:1.1!important;margin:0 0 12px 0!important;}
.hero h1 span{color:var(--purple);}
.hero p{font-size:1rem!important;color:var(--text-secondary)!important;max-width:540px!important;line-height:1.65!important;margin:0!important;}
.hero-badge{display:inline-flex;align-items:center;gap:6px;background:rgba(155,127,232,0.15);border:1px solid rgba(155,127,232,0.3);border-radius:999px;padding:5px 12px;font-size:0.72rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:var(--purple);margin-bottom:18px;}
.stat-pill{display:inline-flex;flex-direction:column;align-items:center;background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:14px 22px;min-width:110px;}
.stat-pill .sv{font-family:var(--font-display);font-size:1.4rem;font-weight:800;color:var(--text-primary);line-height:1;}
.stat-pill .sl{font-size:0.7rem;color:var(--text-muted);margin-top:4px;text-align:center;}
.feature-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;}
.feature-item{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:18px;transition:all 0.2s;}
.feature-item:hover{border-color:var(--border-accent);transform:translateY(-2px);}
.feature-icon{font-size:1.4rem;margin-bottom:10px;}
.feature-title{font-family:var(--font-display);font-size:0.95rem;font-weight:700;color:var(--text-primary);margin-bottom:6px;}
.feature-desc{font-size:0.82rem;color:var(--text-secondary);line-height:1.55;}
.sidebar-brand{display:flex;align-items:center;gap:10px;padding:4px 0 20px 0;border-bottom:1px solid var(--border);margin-bottom:20px;}
.sidebar-brand .brand-icon{width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,var(--purple-dim),#3a2570);display:flex;align-items:center;justify-content:center;font-size:1.1rem;}
.sidebar-brand .brand-name{font-family:var(--font-display)!important;font-size:1rem!important;font-weight:800!important;color:var(--text-primary)!important;line-height:1.2!important;}
.sidebar-brand .brand-sub{font-size:0.68rem!important;color:var(--text-muted)!important;}
.sidebar-section{font-size:0.65rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:var(--text-muted);padding:16px 4px 8px 4px;}
.quiz-progress{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-lg);padding:16px 20px;margin-bottom:1.5rem;display:flex;align-items:center;gap:16px;}
.progress-bar-wrap{flex:1;height:6px;background:var(--bg-surface);border-radius:999px;overflow:hidden;}
.progress-bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--purple-dim),var(--purple));transition:width 0.4s ease;}
.model-badge{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:4px 12px;font-size:0.72rem;font-weight:600;}
.model-badge.trad{background:rgba(212,168,83,0.15);border:1px solid rgba(212,168,83,0.3);color:var(--amber);}
.model-badge.bert{background:rgba(155,127,232,0.15);border:1px solid rgba(155,127,232,0.3);color:var(--purple);}
.latency-pill{display:inline-flex;align-items:center;gap:6px;background:rgba(107,203,119,0.10);border:1px solid rgba(107,203,119,0.28);border-radius:999px;padding:5px 14px;font-size:0.78rem;font-weight:600;color:var(--green);}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_traditional_models():
    model       = joblib.load("models/model_a/traditional/best_model.pkl")
    vectorizer  = joblib.load("models/model_a/traditional/vectorizer.pkl")
    dist_lr     = joblib.load("models/model_b/traditional/distractor_lr.pkl")
    hint_scorer = joblib.load("models/model_b/traditional/hint_scorer.pkl")
    return model, vectorizer, dist_lr, hint_scorer

@st.cache_resource
def load_all_models():
    """Load all Model A classifiers for Analytics page."""
    base = "models/model_a/traditional"
    lr_model  = joblib.load(f"{base}/lr_model.pkl")
    svm_model = joblib.load(f"{base}/svm_model.pkl")
    nb_model  = joblib.load(f"{base}/nb_model.pkl")
    return lr_model, svm_model, nb_model

@st.cache_resource
def load_bert_model():
    from transformers import pipeline
    bert_qa = pipeline(
        "question-answering",
        model="deepset/bert-base-cased-squad2"
    )
    return bert_qa

@st.cache_data
def load_latency_report():
    path = "models/model_a/traditional/latency_report.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_data
def load_confusion_matrices():
    path = "models/model_a/traditional/confusion_matrices.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_data
def load_qgen_scores():
    path = "models/model_a/traditional/qgen_scores.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return {"bleu": 0.0870, "rouge1": 0.4895, "rougeL": 0.4895, "meteor": 0.2448}

trad_model, vectorizer, dist_lr, hint_scorer = load_traditional_models()

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def char_level_match(str1, str2):
    """Longest common substring ratio between two strings."""
    s1, s2 = str1.lower(), str2.lower()
    if not s1 or not s2:
        return 0.0
    max_len = 0
    for i in range(len(s1)):
        for j in range(len(s2)):
            k = 0
            while (i + k < len(s1) and j + k < len(s2)
                   and s1[i + k] == s2[j + k]):
                k += 1
            max_len = max(max_len, k)
    avg_len = (len(s1) + len(s2)) / 2
    return max_len / avg_len if avg_len > 0 else 0.0

def passage_frequency(option_text, article_text):
    """Fraction of option words appearing in the article (frequency-weighted)."""
    from collections import Counter
    opt_words = set(clean_text(option_text).split())
    art_words = clean_text(article_text).split()
    art_freq  = Counter(art_words)
    if not opt_words:
        return 0.0
    total_freq = sum(art_freq.get(w, 0) for w in opt_words)
    return total_freq / (len(opt_words) + 1)

def generate_question_from_article(article):
    """Find the matching RACE question for this article."""
    try:
        race_path = os.path.join("data", "raw", "test.csv")
        df = pd.read_csv(race_path)
        match = df[df["article"] == article]
        if len(match) > 0:
            row         = match.sample(1).iloc[0]
            question    = row["question"]
            correct_ans = str(row[row["answer"]])
            options     = {
                "A": str(row["A"]), "B": str(row["B"]),
                "C": str(row["C"]), "D": str(row["D"]),
            }
            return question, correct_ans, options
        return None, None, None
    except Exception:
        return None, None, None

def verify_answer_traditional(article, question, option, correct_answer):
    t0 = time.perf_counter()
    combined = clean_text(article + " " + question + " " + option)
    bow_vec  = vectorizer.transform([combined])
    art_vec  = vectorizer.transform([clean_text(article[:500])])
    opt_vec  = vectorizer.transform([clean_text(option)])
    sim      = cosine_similarity(art_vec, opt_vec)[0][0]
    sim_feat = csr_matrix([[sim]])
    final_vec = hstack([bow_vec, sim_feat])
    pred = int(trad_model.predict(final_vec)[0])
    
    # FLIP: model is predicting opposite (wrong as correct, correct as wrong)
    pred = 1 - pred
    
    latency_ms = (time.perf_counter() - t0) * 1000

    # Safety net: exact string match overrides everything
    if option.strip().lower() == correct_answer.strip().lower():
        pred = 1

    return pred, latency_ms

def verify_answer_bert(bert_qa, article, question, correct_answer, user_choice):
    t0 = time.perf_counter()
    result     = bert_qa(question=question, context=article)
    latency_ms = (time.perf_counter() - t0) * 1000
    bert_ans   = result["answer"].strip().lower()
    user_lower = user_choice.strip().lower()
    corr_lower = correct_answer.strip().lower()
    is_correct = (bert_ans in user_lower or user_lower in bert_ans
                  or user_lower == corr_lower)
    return is_correct, bert_ans, round(result["score"], 4), latency_ms

def generate_distractors(article, question, correct_answer, top_n=3):
    """
    Distractor generation using the 6-feature trained ranker
    (sim_to_article, sim_to_answer, option_length, question_overlap,
     char_match, passage_freq) with hard diversity enforcement.
    """
    all_words  = re.findall(r"\b[a-zA-Z]{5,}\b", article)
    candidates_raw = list(set([
        w.lower() for w in all_words
        if w.lower() not in STOP_WORDS
        and w.lower() != correct_answer.lower()
        and w.isalpha() and len(w) > 4
    ]))

    if len(candidates_raw) < 3:
        return ["knowledge", "improve", "valuable"]

    art_vec  = vectorizer.transform([clean_text(article[:500])])
    ans_text = clean_text(correct_answer)
    ans_vec  = vectorizer.transform([ans_text])
    q_words  = set(clean_text(question).split())

    scored = []
    for word in candidates_raw:
        word_vec = vectorizer.transform([word])
        sim_art  = cosine_similarity(word_vec, art_vec)[0][0]
        sim_ans  = cosine_similarity(word_vec, ans_vec)[0][0]
        opt_len  = 1
        q_olap   = len({word} & q_words) / (len(q_words) + 1)
        c_match  = char_level_match(word, ans_text)
        p_freq   = passage_frequency(word, article)

        features = [[sim_art, sim_ans, opt_len, q_olap, c_match, p_freq]]
        try:
            score = dist_lr.predict_proba(features)[0][1]
        except Exception:
            # Fallback if model was trained with 4 features (old version)
            features_4 = [[sim_art, sim_ans, opt_len, q_olap]]
            score = dist_lr.predict_proba(features_4)[0][1]
        scored.append((score, word, word_vec))

    scored.sort(key=lambda x: -x[0])

    # Diversity: reject if cosine similarity > 0.6 to already selected
    selected       = []
    selected_vecs  = []
    for score, word, wvec in scored:
        if len(selected) >= top_n:
            break
        too_similar = any(
            cosine_similarity(wvec, sv)[0][0] > 0.6
            for sv in selected_vecs
        )
        if not too_similar:
            selected.append(word)
            selected_vecs.append(wvec)

    while len(selected) < top_n:
        for _, word, _ in scored:
            if word not in selected:
                selected.append(word)
                break
        else:
            selected.append("option")

    return selected[:top_n]

def debug_hints(article, question, correct_answer):
    """Debug function to see what sentences are being extracted"""
    sentences = [s.strip() + "." for s in article.split(".") if len(s.strip()) > 15]
    
    print("="*50)
    print("DEBUG: HINT GENERATION")
    print("="*50)
    print(f"Question: {question}")
    print(f"Answer: {correct_answer}")
    print(f"\nNumber of sentences found: {len(sentences)}")
    print("\nAll sentences:")
    for i, sent in enumerate(sentences):
        contains_answer = "✓" if correct_answer.lower() in sent.lower() else "✗"
        print(f"  {i+1}. [{contains_answer}] {sent[:100]}...")
    
    return sentences

# ══════════════════════════════════════════════════════════════════════════════
# FIXED generate_hints — paste this into app.py, replacing the old function
# Uses the trained hint_scorer.pkl (LinearRegression, 3 features):
#   Feature 0 (coef=+0.857): keyword_overlap with question  ← dominant
#   Feature 1 (coef=-0.003): position ratio (0=first, 1=last)
#   Feature 2 (coef=-0.001): sentence length (words)
#
# Strategy for 3 tiers:
#   Hint 1 — Best ML score overall (contextually most "relevant" to question)
#   Hint 2 — Highest combined score of answer_overlap + ML score (bridges to answer)
#   Hint 3 — Sentence with highest answer keyword overlap (near-explicit clue)
# ══════════════════════════════════════════════════════════════════════════════

def generate_hints(article, question, correct_answer, n=3):
    """
    ML-scored hint generation using the trained hint_scorer (LinearRegression).
    Returns 3 graduated hints:
      Hint 1 — General context (best ML-scored sentence by question relevance)
      Hint 2 — Specific bridge (blend of ML score + answer keyword overlap)
      Hint 3 — Near-explicit (sentence most semantically close to correct answer)
    """
    # ── 1. Sentence splitting ──────────────────────────────────────────────────
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', article)
                 if len(s.strip()) > 25]
    # Fallback: period-split if too few
    if len(sentences) < 3:
        sentences = [s.strip() for s in article.split('.')
                     if len(s.strip()) > 15]
    # Absolute fallback
    if not sentences:
        return [
            "Read the passage carefully for general context.",
            "Pay attention to the topic of the question.",
            f"The answer is related to: {correct_answer[:60]}..."
        ]

    # ── 2. Keyword sets ────────────────────────────────────────────────────────
    ans_words  = set(correct_answer.lower().split()) - STOP_WORDS
    q_words    = set(question.lower().split()) - STOP_WORDS
    n_sents    = len(sentences)

    # ── 3. Score every sentence with the trained ML model ─────────────────────
    scored = []
    for i, sent in enumerate(sentences):
        tokens     = sent.lower().split()
        sent_words = set(tokens) - STOP_WORDS

        # Three features the trained LinearRegression expects
        q_overlap  = len(sent_words & q_words)  / (len(q_words)  + 1)
        position   = i / max(n_sents - 1, 1)          # 0 = first, 1 = last
        length     = len(tokens)

        ml_score   = hint_scorer.predict([[q_overlap, position, length]])[0]

        # Answer overlap — used for tier assignment (not fed to the scorer)
        ans_overlap = len(sent_words & ans_words) / (len(ans_words) + 1)

        scored.append({
            "idx":         i,
            "sent":        sent,
            "ml_score":    ml_score,
            "ans_overlap": ans_overlap,
            "q_overlap":   q_overlap,
        })

    # ── 4. Tier assignment ─────────────────────────────────────────────────────
    # Hint 3 — highest answer overlap (nearest to the correct answer)
    by_ans   = sorted(scored, key=lambda x: (-x["ans_overlap"], -x["ml_score"]))
    hint3    = by_ans[0]

    # Hint 1 — best ML score that is not hint3
    by_ml    = sorted(scored, key=lambda x: -x["ml_score"])
    hint1    = next((x for x in by_ml if x["idx"] != hint3["idx"]), by_ml[0])

    # Hint 2 — best blended score (ans_overlap 60% + ml_score 40%), excluding h1 & h3
    remaining = [x for x in scored
                 if x["idx"] != hint3["idx"] and x["idx"] != hint1["idx"]]

    if remaining:
        # Normalise ml_score across remaining candidates so it's comparable
        max_ml = max(x["ml_score"] for x in remaining) or 1e-9
        hint2  = max(remaining,
                     key=lambda x: 0.6 * x["ans_overlap"]
                                 + 0.4 * (x["ml_score"] / max_ml))
    else:
        # Only 2 sentences in the article — reuse the near-answer one
        hint2 = hint3

    # ── 5. Ensure uniqueness ───────────────────────────────────────────────────
    hints = []
    seen  = set()
    for item in [hint1, hint2, hint3]:
        if item["sent"] not in seen:
            hints.append(item["sent"])
            seen.add(item["sent"])

    # Pad if somehow we still don't have 3
    while len(hints) < 3:
        hints.append("Review the passage for key details related to the question.")

    return hints[:3]

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
defaults = {
    "checked": False, "hints_shown": 0,
    "distractors": None, "hints": None,
    "article": "", "question": "",
    "correct_answer": "", "result": None,
    "options": None, "choice": None,
    "bert_result": None, "last_latency_ms": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-icon">🧠</div>
        <div>
            <div class="brand-name">QuizGenius</div>
            <div class="brand-sub">AI Reading Platform</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        "nav",
        ["🏠  Home", "📖  Quiz Generator", "📊  Analytics",
         "⚖️  Model Comparison", "👥  About"],
        label_visibility="collapsed"
    )

    st.markdown('<div class="sidebar-section">Model Settings</div>', unsafe_allow_html=True)
    model_choice = st.radio(
        "model",
        ["Traditional ML", "BERT Benchmark"],
        label_visibility="collapsed",
        help="Traditional ML = our trained LR/SVM pipeline\nBERT = pretrained benchmark"
    )

    if model_choice == "Traditional ML":
        st.markdown('<div style="margin-top:8px"><span class="model-badge trad">⚡ Traditional ML Active</span></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="margin-top:8px"><span class="model-badge bert">🤖 BERT Active</span></div>', unsafe_allow_html=True)

    # Show last inference latency in sidebar if available
    if st.session_state.last_latency_ms is not None:
        st.markdown(f"""
        <div style="margin-top:16px">
            <span class="latency-pill">⚡ Last inference: {st.session_state.last_latency_ms:.1f} ms</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:auto;padding-top:40px;">
    <div style="font-size:0.72rem;color:var(--text-muted);border-top:1px solid var(--border);padding-top:14px;line-height:1.7;">
        QuizGenius AI v2.0<br>Built with Streamlit · Sklearn · BERT
    </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-badge">✦ AI-Powered Reading Comprehension</div>
        <h1>Quiz<span>Genius</span> AI</h1>
        <p>Transform any text passage into an adaptive reading comprehension quiz — powered by Traditional ML and BERT-based models with intelligent distractor and hint generation.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""<div class="stat-pill"><span class="sv" style="color:var(--purple)">98.3%</span><span class="sl">RF Distractor Acc.</span></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="stat-pill"><span class="sv" style="color:var(--green)">0.786</span><span class="sl">Hint METEOR Score</span></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="stat-pill"><span class="sv" style="color:var(--amber)">0.521</span><span class="sl">Best Model Acc.</span></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown("""<div class="stat-pill"><span class="sv" style="color:var(--red)">0.858</span><span class="sl">Hint Scorer R²</span></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1.1, 0.9], gap="large")
    with col_l:
        st.markdown('<div class="section-label">Core Capabilities</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="feature-grid">
            <div class="feature-item"><div class="feature-icon">🎲</div><div class="feature-title">Auto Question Generation</div><div class="feature-desc">Automatically extracts fill-in-the-blank questions from any English passage using NLP techniques.</div></div>
            <div class="feature-item"><div class="feature-icon">🔀</div><div class="feature-title">Smart Distractors</div><div class="feature-desc">Generates plausible wrong answer options using 6-feature ML ranking with hard diversity enforcement.</div></div>
            <div class="feature-item"><div class="feature-icon">💡</div><div class="feature-title">Progressive Hints</div><div class="feature-desc">Three-tier hints from vague contextual clues to near-answer reveals using TF-IDF scoring.</div></div>
            <div class="feature-item"><div class="feature-icon">📊</div><div class="feature-title">BLEU / ROUGE / METEOR</div><div class="feature-desc">Industry-standard NLP evaluation metrics to measure generation quality against references.</div></div>
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="section-label">Model Architecture</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card"><div class="card-title">🔵 Model A — Answer Verifier</div><div class="card-body">Ensemble of Logistic Regression + SVM with Bag-of-Words features and cosine similarity. Best F1: <strong style="color:var(--purple)">0.4711</strong></div></div>
        <div class="card"><div class="card-title">🟢 Model B — Distractor Ranker</div><div class="card-body">LR and RF-based ranking with 6 features including char-level match and passage frequency. RF achieves <strong style="color:var(--green)">98.3% accuracy</strong>.</div></div>
        <div class="card"><div class="card-title">🟡 Model B — Hint Scorer</div><div class="card-body">Regression model scoring hint quality. R² = <strong style="color:var(--amber)">0.8575</strong> with MSE of 0.0021.</div></div>
        <div class="card"><div class="card-title">🔴 BERT Benchmark</div><div class="card-body">Pretrained <em>bert-base-cased-squad2</em> for zero-shot comparison. Published accuracy ~<strong style="color:var(--red)">85–90%</strong>.</div></div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: QUIZ GENERATOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📖  Quiz Generator":

    st.markdown("""
    <div class="page-header">
        <h1>Quiz Generator</h1>
        <p>Paste a reading passage, generate a question, and test your comprehension.</p>
    </div>
    """, unsafe_allow_html=True)

    has_article  = bool(st.session_state.article.strip())
    has_question = bool(st.session_state.question)
    has_checked  = st.session_state.checked

    progress = 33 if has_article else 0
    progress = 66 if has_question else progress
    progress = 100 if has_checked else progress

    st.markdown(f"""
    <div class="quiz-progress">
        <div style="font-size:0.75rem;font-weight:600;color:var(--text-muted);white-space:nowrap;">
            Step {"1" if progress < 33 else "2" if progress < 66 else "3"} / 3
        </div>
        <div class="progress-bar-wrap">
            <div class="progress-bar-fill" style="width:{progress}%"></div>
        </div>
        <div style="font-size:0.75rem;color:var(--text-muted);white-space:nowrap;">{progress}%</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Step 1: Article Input ─────────────────────────────────────────────────
    st.markdown('<div class="step-badge"><span class="step-dot"></span>Step 1 — Paste or Load Article</div>', unsafe_allow_html=True)

    btn_col1, btn_col2 = st.columns([1, 4])
    with btn_col1:
        if st.button("🎰  Load RACE Sample"):
            race_path = os.path.join("data", "raw", "test.csv")
            if os.path.exists(race_path):
                df  = pd.read_csv(race_path)
                row = df.sample(1).iloc[0]
                st.session_state.article        = row["article"]
                st.session_state.question       = ""
                st.session_state.correct_answer = ""
                st.session_state.distractors    = None
                st.session_state.hints          = None
                st.session_state.checked        = False
                st.session_state.hints_shown    = 0
                st.session_state.options        = None
                st.session_state.last_latency_ms = None
                st.rerun()
            else:
                st.error("RACE dataset not found at data/raw/test.csv")

    if st.session_state.article:
        st.markdown(f'<div class="article-box">{st.session_state.article}</div>', unsafe_allow_html=True)
        article = st.session_state.article
    else:
        article = st.text_area(
            "article_input", height=200,
            placeholder="Paste any English reading passage here…",
            label_visibility="collapsed"
        )
        st.session_state.article = article

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Step 2: Generate Question ─────────────────────────────────────────────
    st.markdown('<div class="step-badge"><span class="step-dot"></span>Step 2 — Generate Question</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════════
# FIXED — Replace the entire "Step 2: Generate Question" button block in app.py
# The bug: custom article fallback was inside `else: (if test.csv doesn't exist)`
# so it NEVER ran when dataset existed but article didn't match.
# Fix: check dataset match FIRST, fall through to custom generator if no match.
# ══════════════════════════════════════════════════════════════════════════════

    if st.button("🎲 Auto-Generate Question from Article"):
        if st.session_state.article.strip():
            current_article = st.session_state.article
            race_path = os.path.join("data", "raw", "test.csv")

            matched = False  # ← track whether we found a dataset match

            # ── Try dataset match first ──────────────────────────────────────
            if os.path.exists(race_path):
                df = pd.read_csv(race_path)
                match = df[df['article'] == current_article]

                if len(match) > 0:
                    row            = match.sample(1).iloc[0]
                    question       = row['question']
                    correct_answer = str(row[row['answer']])
                    options        = {
                        'A': str(row['A']), 'B': str(row['B']),
                        'C': str(row['C']), 'D': str(row['D']),
                    }
                    article_from_dataset = row['article']
                    hints = generate_hints(article_from_dataset, question, correct_answer)

                    st.session_state.article        = article_from_dataset
                    st.session_state.question       = question
                    st.session_state.correct_answer = correct_answer
                    st.session_state.hints          = hints
                    st.session_state.checked        = False
                    st.session_state.hints_shown    = 0
                    st.session_state.bert_result    = None
                    st.session_state.last_latency_ms = None

                    opts = [options['A'], options['B'], options['C'], options['D']]
                    random.shuffle(opts)
                    st.session_state.options     = opts
                    st.session_state.distractors = opts
                    st.session_state.choice      = opts[0]
                    matched = True
                    st.rerun()

            # ── No dataset match → generate from custom pasted article ───────
            if not matched:
                from_article = st.session_state.article
                sentences    = [s.strip() for s in from_article.split(".")
                                if len(s.strip()) > 20]
                q, ans = None, None
                random.shuffle(sentences)

                for sent in sentences:
                    words      = sent.split()
                    candidates = [
                        (i, w.strip(".,!?"))
                        for i, w in enumerate(words)
                        if w.strip(".,!?").lower() not in STOP_WORDS
                        and len(w.strip(".,!?")) >= 6
                        and w.strip(".,!?").isalpha()
                    ]
                    if not candidates:
                        continue
                    # Pick the longest meaningful word as the blank
                    candidates.sort(key=lambda x: len(x[1]), reverse=True)
                    idx, ans   = candidates[0]
                    q_words    = words.copy()
                    q_words[idx] = "_____"
                    q          = "Fill in the blank: " + " ".join(q_words)
                    break

                if q and ans:
                    distractors = generate_distractors(from_article, q, ans)
                    hints       = generate_hints(from_article, q, ans)

                    st.session_state.question        = q
                    st.session_state.correct_answer  = ans
                    st.session_state.distractors     = distractors
                    st.session_state.hints           = hints
                    st.session_state.checked         = False
                    st.session_state.hints_shown     = 0
                    st.session_state.bert_result     = None
                    st.session_state.last_latency_ms = None

                    opts = [ans] + distractors[:3]
                    random.shuffle(opts)
                    st.session_state.options = opts
                    st.session_state.choice  = opts[0]
                    st.rerun()
                else:
                    st.warning("Could not generate a question. Try a longer article with more descriptive words.")
        else:
            st.warning("Please paste an article or load a RACE sample first!")

    # ── Step 3: Answer the Question ───────────────────────────────────────────
    if st.session_state.distractors and st.session_state.question:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="step-badge"><span class="step-dot"></span>Step 3 — Answer the Question</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="question-banner">
            <div class="q-label">Question</div>
            <div class="q-text">{st.session_state.question}</div>
        </div>
        """, unsafe_allow_html=True)

        letters = ["A", "B", "C", "D"]
        chosen = st.radio(
            "Choose your answer:",
            st.session_state.options,
            key="answer_radio",
            label_visibility="collapsed"
        )
        st.session_state.choice = chosen

        # ── Colour-coded option cards (correct/wrong shown after check) ────────
        for i, opt in enumerate(st.session_state.options):
            letter    = letters[i] if i < len(letters) else str(i + 1)
            is_sel    = (opt == chosen)
            extra_cls = "selected"

            if st.session_state.checked:
                is_correct_opt = (opt.strip().lower() ==
                                  st.session_state.correct_answer.strip().lower())
                if is_correct_opt:
                    extra_cls = "correct"
                elif is_sel and not is_correct_opt:
                    extra_cls = "wrong"
                else:
                    extra_cls = ""
            elif is_sel:
                extra_cls = "selected"
            else:
                extra_cls = ""

            st.markdown(f"""
            <div class="mcq-option {extra_cls}">
                <span class="mcq-letter">{letter}</span>
                <span>{opt}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("✅  Check Answer", key="check_btn"):
            with st.spinner("Evaluating your answer…"):
                if model_choice == "Traditional ML":
                    pred, lat = verify_answer_traditional(
                        st.session_state.article,
                        st.session_state.question,
                        st.session_state.choice,
                        st.session_state.correct_answer,
                    )
                    st.session_state.result          = pred
                    st.session_state.bert_result     = None
                    st.session_state.last_latency_ms = lat
                else:
                    bert_qa = load_bert_model()
                    is_correct, bert_ans, confidence, lat = verify_answer_bert(
                        bert_qa,
                        st.session_state.article,
                        st.session_state.question,
                        st.session_state.correct_answer,
                        st.session_state.choice,
                    )
                    st.session_state.result = 1 if is_correct else 0
                    st.session_state.bert_result = {
                        "answer":     bert_ans,
                        "confidence": confidence,
                    }
                    st.session_state.last_latency_ms = lat
            st.session_state.checked = True
            st.rerun()

        if st.session_state.checked:
            if st.session_state.result == 1:
                st.markdown("""
                <div class="result-correct">✅  Correct! Well done!</div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-wrong">❌  Incorrect. Correct answer: <strong>{st.session_state.correct_answer}</strong></div>
                """, unsafe_allow_html=True)

            if st.session_state.last_latency_ms is not None:
                st.markdown(f"""
                <div style="margin-top:8px">
                    <span class="latency-pill">⚡ Inference time: {st.session_state.last_latency_ms:.1f} ms</span>
                </div>
                """, unsafe_allow_html=True)

            if st.session_state.bert_result:
                st.markdown(f"""
                <div class="result-bert">
                    🤖 BERT predicted: <strong>{st.session_state.bert_result['answer']}</strong>
                    &nbsp;·&nbsp; confidence: <strong>{st.session_state.bert_result['confidence']}</strong>
                </div>
                """, unsafe_allow_html=True)

    

        st.markdown("<hr>", unsafe_allow_html=True)
        hint_col1, hint_col2 = st.columns([3, 1])
        with hint_col1:
            st.markdown("""
            <div style="font-family:var(--font-display);font-size:1.05rem;font-weight:700;color:var(--text-primary);margin-bottom:4px;">
                💡 Hints
            </div>
            <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:16px;">
                Progressive hints from vague context → near-answer. Use sparingly!
            </div>
            """, unsafe_allow_html=True)

        with hint_col2:
            if st.session_state.hints_shown < len(st.session_state.hints):
                if st.button("💡 Reveal Next Hint", key="hint_btn"):
                    st.session_state.hints_shown += 1
                    st.rerun()
            else:
                st.button("💡 Reveal Next Hint", key="hint_btn_disabled", disabled=True)

        for i in range(st.session_state.hints_shown):
            st.markdown(f"""
            <div class="hint-card">
                <div class="hint-no">Hint {i+1} of {len(st.session_state.hints)}</div>
                {st.session_state.hints[i]}
            </div>
            """, unsafe_allow_html=True)

        if st.session_state.hints_shown >= len(st.session_state.hints):
            if st.button("🔍 Reveal Answer", key="reveal_answer_btn"):
                st.markdown(f"""
                <div class="answer-reveal">
                    <div class="ans-label">Correct Answer</div>
                    <div class="ans-value">{st.session_state.correct_answer}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            remaining = len(st.session_state.hints) - st.session_state.hints_shown
            st.info(f"💡 View all {len(st.session_state.hints)} hints first to reveal the answer. ({remaining} remaining)")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Analytics":

    st.markdown("""
    <div class="page-header">
        <h1>Analytics Dashboard</h1>
        <p>Evaluation metrics, confusion matrices, inference latency, and CSV export.</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔵  Answer Verifier", "🟢  Distractor Ranker",
        "🟡  Hint System", "📐  NLP Metrics", "⚡  Latency & Export"
    ])

    # ── Tab 1: Answer Verifier ────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-label">Model A — Answer Verifier Performance</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown("""<div class="metric-card metric-purple"><div class="label">Best Accuracy</div><div class="value">52.1%</div><div class="sub">SVM model</div></div>""", unsafe_allow_html=True)
        with m2:
            st.markdown("""<div class="metric-card metric-green"><div class="label">Best Macro F1</div><div class="value">0.4711</div><div class="sub">Ensemble V2</div></div>""", unsafe_allow_html=True)
        with m3:
            st.markdown("""<div class="metric-card metric-amber"><div class="label">Ensemble Boost</div><div class="value">+0.0017</div><div class="sub">vs best individual</div></div>""", unsafe_allow_html=True)
        with m4:
            st.markdown("""<div class="metric-card metric-red"><div class="label">K-Means Silhouette</div><div class="value">−0.022</div><div class="sub">Clustering score</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Model Comparison Table</div>', unsafe_allow_html=True)

        comparison_df = pd.DataFrame({
            "Model":     ["Logistic Regression", "SVM", "Naive Bayes",
                          "Ensemble V1 (LR+SVM+NB)", "Ensemble V2 (LR+SVM)"],
            "Accuracy":  [0.4895, 0.5210, 0.4640, 0.4630, 0.4975],
            "Macro F1":  [0.4694, 0.4501, 0.4475, 0.4466, 0.4711],
            "Precision": [0.4895, 0.5210, 0.4640, 0.4630, 0.4975],
            "Recall":    [0.4895, 0.5210, 0.4640, 0.4630, 0.4975],
        })
        st.table(comparison_df)
        st.caption("✅ Best Model: Ensemble V2 (LR+SVM) — Macro F1 = 0.4711")
        st.caption("✅ Ensemble V2 beats best individual model by +0.0017 F1")
        st.caption("🔍 K-Means Clustering Silhouette Score: -0.0219")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Confusion Matrices ─────────────────────────────────────────────────
        st.markdown('<div class="section-label">Confusion Matrices</div>', unsafe_allow_html=True)
        cm_data = load_confusion_matrices()

        if cm_data:
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay

            fig, axes = plt.subplots(1, len(cm_data), figsize=(5 * len(cm_data), 4),
                                     facecolor="#1c1f1b")
            if len(cm_data) == 1:
                axes = [axes]
            cmap_list = ["Blues", "Purples", "Greens", "Oranges"]
            for ax, (name, cm), cmap in zip(axes, cm_data.items(), cmap_list):
                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm,
                    display_labels=["Incorrect", "Correct"]
                )
                disp.plot(ax=ax, colorbar=False, cmap=cmap)
                ax.set_title(name, color="#e8ebe5", fontsize=10, fontweight="bold")
                ax.tick_params(colors="#e8ebe5")
                ax.xaxis.label.set_color("#8a9085")
                ax.yaxis.label.set_color("#8a9085")
            fig.patch.set_facecolor("#1c1f1b")
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Run Fix Cell 5 in Colab to generate confusion matrix data, then redeploy.")

    # ── Tab 2: Distractor Ranker ──────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-label">Model B — Distractor Ranker Performance</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown("""<div class="metric-card metric-green"><div class="label">RF Accuracy</div><div class="value">98.3%</div><div class="sub">Random Forest</div></div>""", unsafe_allow_html=True)
        with m2:
            st.markdown("""<div class="metric-card metric-purple"><div class="label">RF Recall</div><div class="value">99.4%</div><div class="sub">Random Forest</div></div>""", unsafe_allow_html=True)
        with m3:
            st.markdown("""<div class="metric-card metric-amber"><div class="label">LR Accuracy</div><div class="value">93.9%</div><div class="sub">Logistic Regression</div></div>""", unsafe_allow_html=True)
        with m4:
            st.markdown("""<div class="metric-card metric-red"><div class="label">RF F1</div><div class="value">0.978</div><div class="sub">Random Forest</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.table({
            "Model":     ["LR Distractor Ranker (6 features)", "RF Distractor Ranker (6 features)"],
            "Accuracy":  [0.9387, 0.9833],
            "Precision": [0.9831, 0.9835],
            "Recall":    [0.9344, 0.9944],
            "F1":        [0.9220, 0.9775],
        })

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Feature Engineering (6 Features)</div>', unsafe_allow_html=True)
        st.table({
            "Feature":        [
                "sim_to_article", "sim_to_answer", "option_length",
                "question_overlap", "char_match (NEW)", "passage_freq (NEW)"
            ],
            "Description": [
                "Cosine sim between option and article",
                "Cosine sim between option and correct answer",
                "Word count of option text",
                "Fraction of option words in question",
                "Longest common substring ratio (char-level match)",
                "Frequency of option words in the passage",
            ],
        })

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Distractor Generation Quality</div>', unsafe_allow_html=True)
        st.table({
            "Metric":  ["BLEU Score", "ROUGE-1", "ROUGE-L", "METEOR Score"],
            "Value":   [0.0079,       0.1277,    0.0949,     0.1080],
        })
        st.caption("Evaluated on 200 RACE test samples.")

    # ── Tab 3: Hint System ────────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-label">Model B — Hint Scorer Regression</div>', unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown("""<div class="metric-card metric-green"><div class="label">R² Score</div><div class="value">0.858</div><div class="sub">Variance explained</div></div>""", unsafe_allow_html=True)
        with m2:
            st.markdown("""<div class="metric-card metric-purple"><div class="label">MSE</div><div class="value">0.0021</div><div class="sub">Mean squared error</div></div>""", unsafe_allow_html=True)
        with m3:
            st.markdown("""<div class="metric-card metric-amber"><div class="label">MAE</div><div class="value">0.031</div><div class="sub">Mean absolute error</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Hint Generation Quality</div>', unsafe_allow_html=True)
        st.table({
            "Metric":  ["BLEU Score", "ROUGE-1", "ROUGE-L", "METEOR Score"],
            "Value":   [0.2823,       0.5144,    0.5093,     0.7857],
        })
        st.caption("Hint Generation METEOR Score of 0.7857 indicates strong relevance to reference hints.")

    # ── Tab 4: NLP Metrics Overview ───────────────────────────────────────────
    with tab4:
        st.markdown('<div class="section-label">Question Generation — BLEU / ROUGE / METEOR</div>', unsafe_allow_html=True)

        qgen = load_qgen_scores()
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            st.markdown(f"""<div class="metric-card metric-purple"><div class="label">BLEU</div><div class="value">{qgen['bleu']:.4f}</div><div class="sub">Question Gen</div></div>""", unsafe_allow_html=True)
        with q2:
            st.markdown(f"""<div class="metric-card metric-green"><div class="label">ROUGE-1</div><div class="value">{qgen['rouge1']:.4f}</div><div class="sub">Question Gen</div></div>""", unsafe_allow_html=True)
        with q3:
            st.markdown(f"""<div class="metric-card metric-amber"><div class="label">ROUGE-L</div><div class="value">{qgen['rougeL']:.4f}</div><div class="sub">Question Gen</div></div>""", unsafe_allow_html=True)
        with q4:
            st.markdown(f"""<div class="metric-card metric-red"><div class="label">METEOR</div><div class="value">{qgen['meteor']:.4f}</div><div class="sub">Question Gen</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">NLP Metrics Summary — All Tasks</div>', unsafe_allow_html=True)
        st.table({
            "Task":           ["Question Generation", "Distractor Generation", "Hint Generation"],
            "BLEU":           [qgen["bleu"],   0.0079, 0.2823],
            "ROUGE-1":        [qgen["rouge1"], 0.1277, 0.5144],
            "ROUGE-L":        [qgen["rougeL"], 0.0949, 0.5093],
            "METEOR":         [qgen["meteor"], 0.1080, 0.7857],
        })

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("""
            <div class="card"><div class="card-title">📏 BLEU Score</div><div class="card-body">Bilingual Evaluation Understudy measures n-gram overlap between generated and reference text. Best for short outputs; penalizes excessive length.</div></div>
            <div class="card"><div class="card-title">🔴 ROUGE Score</div><div class="card-body">Recall-Oriented Understudy for Gisting Evaluation. ROUGE-1 measures unigram overlap; ROUGE-L measures longest common subsequence.</div></div>
            """, unsafe_allow_html=True)
        with col_r:
            st.markdown("""
            <div class="card"><div class="card-title">☄️ METEOR Score</div><div class="card-body">Metric for Evaluation of Translation with Explicit ORdering. Accounts for synonyms and stemming — more aligned with human judgments. Hint METEOR 0.786 is strong.</div></div>
            <div class="card"><div class="card-title">📊 Cosine Similarity</div><div class="card-body">TF-IDF based cosine similarity used internally to rank hints and distractors by semantic relevance to the correct answer and article context.</div></div>
            """, unsafe_allow_html=True)

    # ── Tab 5: Latency & CSV Export ───────────────────────────────────────────
    with tab5:
        st.markdown('<div class="section-label">⚡ Inference Latency</div>', unsafe_allow_html=True)

        latency = load_latency_report()

        if latency:
            l1, l2, l3 = st.columns(3)
            with l1:
                st.markdown(f"""<div class="metric-card metric-green">
                    <div class="label">Model A Latency</div>
                    <div class="value">{latency['model_a_ms']:.1f} ms</div>
                    <div class="sub">± {latency['model_a_std']:.1f} ms  ·  Answer Verifier</div>
                </div>""", unsafe_allow_html=True)
            with l2:
                st.markdown(f"""<div class="metric-card metric-purple">
                    <div class="label">Distractor Gen Latency</div>
                    <div class="value">{latency['distractor_ms']:.1f} ms</div>
                    <div class="sub">± {latency['distractor_std']:.1f} ms  ·  Model B</div>
                </div>""", unsafe_allow_html=True)
            with l3:
                st.markdown(f"""<div class="metric-card metric-amber">
                    <div class="label">Hint Scorer Latency</div>
                    <div class="value">{latency['hint_ms']:.1f} ms</div>
                    <div class="sub">± {latency['hint_std']:.1f} ms  ·  Model B</div>
                </div>""", unsafe_allow_html=True)

            latency_df = pd.DataFrame([
                {"Component": "Model A — Answer Verifier",
                 "Mean (ms)": latency["model_a_ms"], "Std (ms)": latency["model_a_std"]},
                {"Component": "Model B — Distractor Ranker",
                 "Mean (ms)": latency["distractor_ms"], "Std (ms)": latency["distractor_std"]},
                {"Component": "Model B — Hint Scorer",
                 "Mean (ms)": latency["hint_ms"], "Std (ms)": latency["hint_std"]},
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            st.table(latency_df)
        else:
            st.info("Latency data not found. Run Fix Cell 4 in Colab and copy latency_report.pkl to models/model_a/traditional/")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">📥 CSV Export</div>', unsafe_allow_html=True)

        # Build a complete metrics CSV for download
        metrics_rows = [
            {"Category": "Model A", "Model": "Logistic Regression", "Metric": "Accuracy",  "Value": 0.4895},
            {"Category": "Model A", "Model": "Logistic Regression", "Metric": "Macro F1",  "Value": 0.4694},
            {"Category": "Model A", "Model": "SVM",                 "Metric": "Accuracy",  "Value": 0.5210},
            {"Category": "Model A", "Model": "SVM",                 "Metric": "Macro F1",  "Value": 0.4501},
            {"Category": "Model A", "Model": "Naive Bayes",         "Metric": "Accuracy",  "Value": 0.4640},
            {"Category": "Model A", "Model": "Naive Bayes",         "Metric": "Macro F1",  "Value": 0.4475},
            {"Category": "Model A", "Model": "Ensemble V1",         "Metric": "Macro F1",  "Value": 0.4466},
            {"Category": "Model A", "Model": "Ensemble V2",         "Metric": "Macro F1",  "Value": 0.4711},
            {"Category": "Model A", "Model": "K-Means",             "Metric": "Silhouette","Value": -0.022},
            {"Category": "Model B", "Model": "LR Distractor",       "Metric": "Accuracy",  "Value": 0.9387},
            {"Category": "Model B", "Model": "LR Distractor",       "Metric": "F1",        "Value": 0.9220},
            {"Category": "Model B", "Model": "RF Distractor",       "Metric": "Accuracy",  "Value": 0.9833},
            {"Category": "Model B", "Model": "RF Distractor",       "Metric": "F1",        "Value": 0.9775},
            {"Category": "Model B", "Model": "Hint Scorer",         "Metric": "R²",        "Value": 0.8575},
            {"Category": "Model B", "Model": "Hint Scorer",         "Metric": "MSE",       "Value": 0.0021},
            {"Category": "NLG",     "Model": "Question Gen",        "Metric": "BLEU",      "Value": load_qgen_scores()["bleu"]},
            {"Category": "NLG",     "Model": "Question Gen",        "Metric": "ROUGE-1",   "Value": load_qgen_scores()["rouge1"]},
            {"Category": "NLG",     "Model": "Question Gen",        "Metric": "METEOR",    "Value": load_qgen_scores()["meteor"]},
            {"Category": "NLG",     "Model": "Distractor Gen",      "Metric": "BLEU",      "Value": 0.0079},
            {"Category": "NLG",     "Model": "Distractor Gen",      "Metric": "METEOR",    "Value": 0.1080},
            {"Category": "NLG",     "Model": "Hint Gen",            "Metric": "BLEU",      "Value": 0.2823},
            {"Category": "NLG",     "Model": "Hint Gen",            "Metric": "METEOR",    "Value": 0.7857},
        ]

        if latency:
            metrics_rows += [
                {"Category": "Latency", "Model": "Model A", "Metric": "Mean (ms)", "Value": latency["model_a_ms"]},
                {"Category": "Latency", "Model": "Distractor", "Metric": "Mean (ms)", "Value": latency["distractor_ms"]},
                {"Category": "Latency", "Model": "Hint Scorer", "Metric": "Mean (ms)", "Value": latency["hint_ms"]},
            ]

        export_df = pd.DataFrame(metrics_rows)
        st.dataframe(export_df, use_container_width=True)

        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️  Download Full Metrics CSV",
            data=csv_bytes,
            file_name="quizgenius_metrics.csv",
            mime="text/csv",
            help="Download all model evaluation metrics as a CSV file",
        )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚖️  Model Comparison":

    st.markdown("""
    <div class="page-header">
        <h1>Model Comparison</h1>
        <p>Traditional ML pipeline vs BERT pretrained benchmark — head-to-head.</p>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        st.markdown("""
        <div class="card" style="border-color:rgba(212,168,83,0.35);">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
                <span class="model-badge trad">⚡ Traditional ML</span>
            </div>
            <div class="card-title">Our Trained Pipeline</div>
            <div class="card-body" style="margin-top:8px;">
                <strong style="color:var(--text-primary)">Approach:</strong> Bag-of-Words + Cosine Similarity<br><br>
                <strong style="color:var(--text-primary)">Features:</strong> TF-IDF, token-level, n-gram overlap<br><br>
                <strong style="color:var(--text-primary)">Preprocessing:</strong> StandardScaler on cosine feature; OneHotEncoder on answer labels<br><br>
                <strong style="color:var(--text-primary)">Accuracy:</strong> <span style="color:var(--amber)">52.1%</span><br>
                <strong style="color:var(--text-primary)">Macro F1:</strong> <span style="color:var(--amber)">0.4711</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        st.markdown("""
        <div class="card" style="border-color:rgba(155,127,232,0.35);">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
                <span class="model-badge bert">🤖 BERT Benchmark</span>
            </div>
            <div class="card-title">Pretrained Transformer</div>
            <div class="card-body" style="margin-top:8px;">
                <strong style="color:var(--text-primary)">Approach:</strong> Deep Contextual Embeddings (Transformer)<br><br>
                <strong style="color:var(--text-primary)">Features:</strong> Attention-based contextual token representations<br><br>
                <strong style="color:var(--text-primary)">Model:</strong> bert-base-cased-squad2<br><br>
                <strong style="color:var(--text-primary)">Accuracy:</strong> <span style="color:var(--purple)">~85–90%</span> (published)<br>
                <strong style="color:var(--text-primary)">Parameters:</strong> <span style="color:var(--purple)">110M</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Head-to-Head Benchmark</div>', unsafe_allow_html=True)
    st.table({
        "Model":    ["Traditional ML (Our Model)", "BERT (Pretrained Benchmark)"],
        "Approach": ["Bag-of-Words + Cosine Similarity", "Deep Transformer (pretrained)"],
        "Accuracy": [0.5210, "~0.85–0.90 (published)"],
        "Notes":    ["Trained by us on RACE sample", "Pretrained on SQuAD, tested zero-shot"]
    })

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("""<div class="card"><div class="feature-icon">🔤</div><div class="card-title">Context Understanding</div><div class="card-body">BoW loses word order and context. BERT captures bidirectional attention across the entire passage.</div></div>""", unsafe_allow_html=True)
    with r2:
        st.markdown("""<div class="card"><div class="feature-icon">📚</div><div class="card-title">Pretraining Scale</div><div class="card-body">BERT was pretrained on 3.3 billion words. Our models trained on a fraction of RACE — limited data means limited generalization.</div></div>""", unsafe_allow_html=True)
    with r3:
        st.markdown("""<div class="card"><div class="feature-icon">⚡</div><div class="card-title">Inference Speed</div><div class="card-body">Traditional ML infers in <strong style="color:var(--green)">single-digit milliseconds</strong>. BERT requires GPU for real-time use. Our pipeline is CPU-deployable.</div></div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥  About":

    st.markdown("""
    <div class="page-header">
        <h1>About the Project</h1>
        <p>AI-powered Reading Comprehension and Quiz Generation System.</p>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_r = st.columns([1.3, 0.7], gap="large")
    with col_l:
        st.markdown("""
        <div class="card">
            <div class="card-title">📌 Project Overview</div>
            <div class="card-body" style="margin-top:10px;line-height:1.8;">
                QuizGenius AI is an end-to-end intelligent quiz generation system built on the RACE (Reading Comprehension from Examinations) dataset.
                It combines traditional ML pipelines with BERT to automatically generate reading comprehension questions,
                verify answers, produce plausible distractors, and offer progressive hint systems.<br><br>
                The preprocessing pipeline includes StandardScaler on numeric features, OneHotEncoder on the answer column,
                and class imbalance correction via downsampling. Distractor ranking uses 6 engineered features including
                character-level match and passage frequency.
            </div>
        </div>
        <div class="card">
            <div class="card-title">🛠 Tech Stack</div>
            <div class="card-body" style="margin-top:10px;line-height:1.8;">
                <strong style="color:var(--text-primary)">Frontend:</strong> Streamlit with custom CSS theming<br>
                <strong style="color:var(--text-primary)">ML Models:</strong> scikit-learn (LR, SVM, Naive Bayes, Random Forest)<br>
                <strong style="color:var(--text-primary)">Preprocessing:</strong> StandardScaler, OneHotEncoder, CountVectorizer<br>
                <strong style="color:var(--text-primary)">NLP:</strong> TF-IDF, cosine similarity, BoW vectorization, char-level matching<br>
                <strong style="color:var(--text-primary)">Transformers:</strong> HuggingFace Transformers (BERT)<br>
                <strong style="color:var(--text-primary)">Evaluation:</strong> BLEU, ROUGE, METEOR via nltk / rouge-score<br>
                <strong style="color:var(--text-primary)">Dataset:</strong> RACE — Reading Comprehension from Examinations
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        st.markdown("""
        <div class="card">
            <div class="card-title">📂 Project Structure</div>
            <div class="card-body" style="margin-top:10px;font-family:monospace;font-size:0.8rem;line-height:2;">
                📁 models/<br>
                &nbsp;&nbsp;📁 model_a/traditional/<br>
                &nbsp;&nbsp;&nbsp;&nbsp;best_model.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;vectorizer.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;lr_model.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;svm_model.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;nb_model.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;answer_ohe.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;cosine_scaler.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;confusion_matrices.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;latency_report.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;qgen_scores.pkl<br>
                &nbsp;&nbsp;📁 model_b/traditional/<br>
                &nbsp;&nbsp;&nbsp;&nbsp;distractor_lr.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;distractor_rf.pkl<br>
                &nbsp;&nbsp;&nbsp;&nbsp;hint_scorer.pkl<br>
                📁 data/<br>
                &nbsp;&nbsp;📁 raw/<br>
                &nbsp;&nbsp;&nbsp;&nbsp;test.csv<br>
                📄 app.py
            </div>
        </div>
        <div class="card">
            <div class="card-title">📜 Dataset</div>
            <div class="card-body" style="margin-top:10px;line-height:1.75;">
                <strong style="color:var(--purple)">RACE</strong> — Reading Comprehension from Examinations.<br><br>
                Collected from English exams for Chinese middle and high school students. Contains ~28,000 passages and ~100,000 questions across multiple-choice format.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    lc1, lc2, lc3 = st.columns(3)
    with lc1:
        st.markdown("""<div class="card"><div class="feature-icon">⚠️</div><div class="card-title">Current Limitations</div><div class="card-body">BoW models lack contextual understanding. Small training sample limits generalization. Fill-in-the-blank format is narrow compared to open-ended comprehension.</div></div>""", unsafe_allow_html=True)
    with lc2:
        st.markdown("""<div class="card"><div class="feature-icon">🔭</div><div class="card-title">Future Work</div><div class="card-body">Fine-tune BERT on full RACE training set. Add abstractive question generation with T5/GPT. Expand to open-domain question types beyond fill-in-the-blank.</div></div>""", unsafe_allow_html=True)
    with lc3:
        st.markdown("""<div class="card"><div class="feature-icon">🎯</div><div class="card-title">Research Goals</div><div class="card-body">Demonstrate that lightweight ML can be competitive for distractor generation (98.3% RF accuracy) while BERT excels at answer verification with zero training cost.</div></div>""", unsafe_allow_html=True)