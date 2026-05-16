"""
src/preprocess.py
─────────────────
Text cleaning and feature-extraction pipeline for the Spam Classifier.

Public API
----------
clean_text(text)                   → str
tokenize_and_lemmatize(text)       → list[str]
build_tfidf_vectorizer(corpus)     → TfidfVectorizer (fitted)
transform_texts(vectorizer, texts) → scipy.sparse matrix
get_token_weights(text, vectorizer, top_n) → list[tuple[str, float]]
"""

from __future__ import annotations

import logging
import re
import string
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# NLTK bootstrap
# ──────────────────────────────────────────────────────────────────────────────

try:
    import nltk  # type: ignore
    from nltk.corpus import stopwords  # type: ignore
    from nltk.stem import WordNetLemmatizer  # type: ignore
    from nltk.tokenize import word_tokenize  # type: ignore

    def _ensure_nltk() -> None:
        for resource in [
            ("tokenizers/punkt", "punkt"),
            ("tokenizers/punkt_tab", "punkt_tab"),
            ("corpora/stopwords", "stopwords"),
            ("corpora/wordnet", "wordnet"),
            ("corpora/omw-1.4", "omw-1.4"),
        ]:
            try:
                nltk.data.find(resource[0])
            except LookupError:
                nltk.download(resource[1], quiet=True)

    _ensure_nltk()
    _NLTK_OK = True
    _STOP_WORDS: set[str] = set(stopwords.words("english"))
    _LEMMATIZER = WordNetLemmatizer()

except ImportError:
    _NLTK_OK = False
    _STOP_WORDS = set()
    _LEMMATIZER = None  # type: ignore
    logger.warning("NLTK not available — falling back to basic tokenization.")


# ──────────────────────────────────────────────────────────────────────────────
# Regex patterns compiled once
# ──────────────────────────────────────────────────────────────────────────────

_RE_URL = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\S+@\S+\.\S+", re.IGNORECASE)
_RE_PHONE = re.compile(r"\b(?:\+?\d[\d\s\-().]{7,}\d)\b")
_RE_CURRENCY = re.compile(r"[$£€₹¥]\s?\d+[\d,.]*|[\d,.]+\s?[$£€₹¥]")
_RE_NUMBERS = re.compile(r"\b\d+\b")
_RE_EXTRA_SPACE = re.compile(r"\s+")
_RE_NON_ASCII = re.compile(r"[^\x00-\x7F]+")


# ──────────────────────────────────────────────────────────────────────────────
# Core text-cleaning function
# ──────────────────────────────────────────────────────────────────────────────

def clean_text(
    text: str,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    keep_currency_token: bool = True,
) -> str:
    """
    Full text cleaning pipeline for spam classification.

    Steps
    -----
    1.  Lower-case
    2.  Replace URLs          → ``__URL__``
    3.  Replace emails        → ``__EMAIL__``
    4.  Replace phone numbers → ``__PHONE__``
    5.  Replace currency      → ``__MONEY__`` (optional)
    6.  Replace bare numbers  → ``__NUM__``
    7.  Strip punctuation
    8.  Tokenize
    9.  Remove stop-words (optional)
    10. Lemmatize (optional)
    11. Rejoin tokens

    Parameters
    ----------
    text : str
        Raw input text.
    remove_stopwords : bool
        Whether to remove English stop-words (default True).
    lemmatize : bool
        Whether to lemmatize tokens using WordNetLemmatizer (default True).
    keep_currency_token : bool
        Replace currency patterns with ``__MONEY__`` instead of removing them.

    Returns
    -------
    str
        Cleaned text ready for vectorisation.
    """
    if not text or not isinstance(text, str):
        return ""

    text = text.lower()
    text = _RE_URL.sub(" __URL__ ", text)
    text = _RE_EMAIL.sub(" __EMAIL__ ", text)
    text = _RE_PHONE.sub(" __PHONE__ ", text)

    if keep_currency_token:
        text = _RE_CURRENCY.sub(" __MONEY__ ", text)

    text = _RE_NUMBERS.sub(" __NUM__ ", text)

    # Remove punctuation (but keep our placeholder underscores)
    text = text.translate(
        str.maketrans(string.punctuation, " " * len(string.punctuation))
    )
    text = _RE_EXTRA_SPACE.sub(" ", text).strip()

    if _NLTK_OK:
        tokens = word_tokenize(text)
    else:
        tokens = text.split()

    if remove_stopwords and _STOP_WORDS:
        tokens = [t for t in tokens if t not in _STOP_WORDS or t.startswith("__")]

    if lemmatize and _LEMMATIZER is not None:
        tokens = [
            _LEMMATIZER.lemmatize(t) if not t.startswith("__") else t
            for t in tokens
        ]

    return " ".join(tokens)


# ──────────────────────────────────────────────────────────────────────────────
# Tokeniser
# ──────────────────────────────────────────────────────────────────────────────

def tokenize_and_lemmatize(text: str) -> List[str]:
    """
    Return a list of lemmatized tokens from *text* (no stop-words removed).

    Useful for word-cloud and frequency analysis.
    """
    cleaned = clean_text(text, remove_stopwords=False, lemmatize=True)
    return cleaned.split()


# ──────────────────────────────────────────────────────────────────────────────
# TF-IDF helpers
# ──────────────────────────────────────────────────────────────────────────────

def build_tfidf_vectorizer(
    corpus: List[str],
    max_features: int = 10_000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """
    Fit and return a TF-IDF vectorizer on *corpus*.

    Parameters
    ----------
    corpus : list[str]
        Pre-cleaned texts.
    max_features : int
        Maximum vocabulary size.
    ngram_range : tuple
        (min_n, max_n) for n-gram extraction.
    min_df : int
        Minimum document frequency to include a term.
    sublinear_tf : bool
        Apply log(1 + tf) scaling.

    Returns
    -------
    TfidfVectorizer
        Fitted vectorizer instance.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        analyzer="word",
    )
    vectorizer.fit(corpus)
    logger.info("TF-IDF fitted: vocab size = %d", len(vectorizer.vocabulary_))
    return vectorizer


def transform_texts(vectorizer: TfidfVectorizer, texts: List[str]):
    """
    Transform a list of pre-cleaned texts using a fitted *vectorizer*.

    Parameters
    ----------
    vectorizer : TfidfVectorizer
        Already-fitted vectorizer.
    texts : list[str]
        Texts to transform.

    Returns
    -------
    scipy.sparse.csr_matrix
    """
    return vectorizer.transform(texts)


# ──────────────────────────────────────────────────────────────────────────────
# Token importance (for UI highlighting)
# ──────────────────────────────────────────────────────────────────────────────

def get_token_weights(
    text: str,
    vectorizer: TfidfVectorizer,
    top_n: int = 10,
) -> List[Tuple[str, float]]:
    """
    Return the top-n tokens in *text* ranked by their TF-IDF weight.

    Useful for highlighting "spam trigger words" in the UI.

    Parameters
    ----------
    text : str
        Raw (uncleaned) input text.
    vectorizer : TfidfVectorizer
        Fitted vectorizer.
    top_n : int
        Maximum number of tokens to return.

    Returns
    -------
    list of (token, weight) sorted descending by weight.
    """
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    feature_names = np.array(vectorizer.get_feature_names_out())
    weights = vec.toarray()[0]

    # Sort and take top-n non-zero
    nonzero_indices = weights.nonzero()[0]
    if len(nonzero_indices) == 0:
        return []

    sorted_idx = nonzero_indices[np.argsort(weights[nonzero_indices])[::-1]]
    top_idx = sorted_idx[:top_n]
    return [(feature_names[i], float(weights[i])) for i in top_idx]


# ──────────────────────────────────────────────────────────────────────────────
# Dataset-level utilities
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_dataframe(df, text_col: str = "text", label_col: str = "label"):
    """
    Clean the *text_col* of *df* and add a *cleaned_text* column.

    Parameters
    ----------
    df : pd.DataFrame
    text_col : str
        Column containing raw message text.
    label_col : str
        Column containing "spam" / "ham" labels.

    Returns
    -------
    pd.DataFrame with a new ``cleaned_text`` column.
    """
    import pandas as pd  # lazy import

    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)
    df["cleaned_text"] = df[text_col].apply(clean_text)
    df[label_col] = df[label_col].str.lower().str.strip()
    df["label_num"] = (df[label_col] == "spam").astype(int)
    return df
