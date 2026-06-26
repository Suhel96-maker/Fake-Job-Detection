"""
Fake Job Posting Detection - Final Prediction System (version-independent build)
==================================================================================
No joblib/scikit-learn pickle dependency at inference time — this avoids the
"input stream corrupted" / version-mismatch errors that can happen when the
training machine and the machine running predictions have different package
versions. Only numpy, scipy, xgboost, nltk and beautifulsoup4 are required.

Usage:
    from predict_job_posting import predict_job_posting
    result = predict_job_posting(
        title="Data Entry Clerk - Work From Home",
        description="Earn $5000/week. No experience needed. Click link to apply.",
        telecommuting=1, has_company_logo=0, has_questions=0,
    )
    print(result)
"""
import re
import json
import math
import numpy as np
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier

import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")

# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
with open(f"{MODEL_DIR}/artifacts.json", "r") as f:
    _art = json.load(f)

_vocab = _art["tfidf_vocabulary"]                  # term -> index
_idf = np.array(_art["tfidf_idf"], dtype=float)     # idf weight per term
_ngram_range = tuple(_art["tfidf_config"]["ngram_range"])
_sublinear_tf = _art["tfidf_config"]["sublinear_tf"]
_meta_scale = np.array(_art["meta_scale"], dtype=float)
_meta_feature_names = _art["meta_feature_names"]
_cat_cols = _art["cat_cols"]
_cat_categories = _art["cat_categories"]
_vocab_size = len(_vocab)

_model = XGBClassifier()
_model.load_model(f"{MODEL_DIR}/final_model.json")

_stop_words = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()
_url_pattern = re.compile(r"http\S+|www\.\S+")
_email_pattern = re.compile(r"\S+@\S+")
_token_pattern = re.compile(r"(?u)\b\w\w+\b")  # sklearn's default token_pattern


# ---------------------------------------------------------------------------
# Text cleaning (identical to training-time preprocessing)
# ---------------------------------------------------------------------------
def _clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = _url_pattern.sub(" ", text)
    text = _email_pattern.sub(" ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and len(t) > 2]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Manual TF-IDF transform (replicates sklearn TfidfVectorizer exactly:
# unigrams+bigrams -> raw counts -> sublinear tf -> * idf_ -> L2 normalize)
# ---------------------------------------------------------------------------
def _tfidf_transform(clean_text):
    tokens = _token_pattern.findall(clean_text)
    ngrams = list(tokens)  # unigrams
    lo, hi = _ngram_range
    if hi >= 2:
        ngrams += [" ".join(tokens[i:i + 2]) for i in range(len(tokens) - 1)]  # bigrams

    counts = {}
    for ng in ngrams:
        idx = _vocab.get(ng)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1

    if not counts:
        return csr_matrix((1, _vocab_size))

    indices = np.array(list(counts.keys()))
    values = np.array(list(counts.values()), dtype=float)
    if _sublinear_tf:
        values = 1.0 + np.log(values)
    values = values * _idf[indices]

    norm = math.sqrt(np.sum(values ** 2))
    if norm > 0:
        values = values / norm

    row = np.zeros(_vocab_size)
    row[indices] = values
    return csr_matrix(row.reshape(1, -1))


# ---------------------------------------------------------------------------
# Main prediction function
# ---------------------------------------------------------------------------
def predict_job_posting(title="", company_profile="", description="", requirements="",
                         benefits="", telecommuting=0, has_company_logo=0, has_questions=0,
                         employment_type="Unknown", required_experience="Unknown",
                         required_education="Unknown"):
    """Classify a single job posting. Returns dict with label, confidence, and explanation."""
    full_text = f"{title} {company_profile} {description} {requirements} {benefits}"
    clean = _clean_text(full_text)
    X_text = _tfidf_transform(clean)

    text_length = len(full_text.split())
    exclaim_count = full_text.count("!")
    has_url = 1 if _url_pattern.search(full_text) else 0
    has_email = 1 if _email_pattern.search(full_text) else 0
    letters = [c for c in full_text if c.isalpha()]
    upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0

    row = {
        "telecommuting": telecommuting, "has_company_logo": has_company_logo,
        "has_questions": has_questions, "text_length": text_length,
        "exclaim_count": exclaim_count, "has_url": has_url, "has_email": has_email,
        "upper_ratio": upper_ratio,
    }
    cat_input = {"employment_type": employment_type, "required_experience": required_experience,
                 "required_education": required_education}
    for col in _cat_cols:
        val = cat_input[col] if cat_input[col] in _cat_categories[col] else "Unknown"
        for cat in _cat_categories[col]:
            row[f"{col}_{cat}"] = 1 if cat == val else 0

    meta_vec = np.array([[row.get(f, 0) for f in _meta_feature_names]], dtype=float)
    meta_scaled = meta_vec / _meta_scale  # StandardScaler(with_mean=False) == divide by scale_

    X_full = hstack([X_text, csr_matrix(meta_scaled)]).tocsr()
    proba = float(_model.predict_proba(X_full)[0][1])
    pred = 1 if proba >= 0.5 else 0

    label = "Fraudulent" if pred == 1 else "Legitimate"
    return {
        "label": label,
        "fraud_probability": round(proba, 4),
        "confidence": f"{proba*100:.1f}% likely fraudulent" if pred == 1 else f"{(1-proba)*100:.1f}% likely legitimate",
    }


if __name__ == "__main__":
    test_cases = [
        dict(
            title="Data Entry Clerk - Work From Home, No Experience",
            description="Earn $5000 per week working from home! No interview required. "
                         "Send your bank details to get started immediately. Limited spots!!!",
            telecommuting=1, has_company_logo=0, has_questions=0,
        ),
        dict(
            title="Senior Software Engineer",
            company_profile="We are a well-established fintech company based in New York, "
                             "publicly listed, founded in 2005, serving 2 million customers.",
            description="We are looking for a Senior Software Engineer to join our backend team. "
                         "You will design scalable APIs, mentor junior engineers, and collaborate "
                         "with product managers on the roadmap.",
            requirements="5+ years experience in Python or Java, strong CS fundamentals, "
                         "experience with distributed systems.",
            benefits="Health insurance, 401k matching, flexible PTO, remote-friendly.",
            telecommuting=0, has_company_logo=1, has_questions=1,
            employment_type="Full-time", required_experience="Mid-Senior level",
            required_education="Bachelor's Degree",
        ),
        dict(
            title="Mystery Shopper Needed Urgently",
            description="Get paid $300 a day to shop! We will mail you a check in advance, "
                         "you just need to wire transfer part of it back to us as processing fee.",
            telecommuting=1, has_company_logo=0, has_questions=0,
        ),
    ]

    for i, case in enumerate(test_cases, 1):
        result = predict_job_posting(**case)
        print(f"\nTest Case {i}: {case['title']}")
        print(" ->", result)