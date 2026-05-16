"""
src/predict.py
──────────────
Unified prediction interface for all 6 spam classifier models.

Public API
----------
load_models()                                    → None  (call once at startup)
predict(text, model_name, save_to_db)            → PredictionResult
get_available_models()                           → list[str]
get_token_highlights(text, top_n)                → list[tuple[str, float]]
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocess import clean_text, get_token_weights
from src.translator import detect_and_translate, TranslationResult

logger = logging.getLogger(__name__)

MODELS_DIR = ROOT / "models"

# ──────────────────────────────────────────────────────────────────────────────
# Model registry
# ──────────────────────────────────────────────────────────────────────────────

#: Display names (as shown in the UI) → internal key
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "Naive Bayes": "naive_bayes",
    "Logistic Regression": "logistic_regression",
    "SVM": "svm",
    "LSTM": "lstm",
    "DistilBERT": "distilbert",
    "Multilingual BERT": "mbert",
}

# Lazy-loaded model cache
_cache: Dict[str, Any] = {}


# ──────────────────────────────────────────────────────────────────────────────
# Loader helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_tfidf():
    """Load and cache the shared TF-IDF vectorizer."""
    if "tfidf" not in _cache:
        path = MODELS_DIR / "tfidf.pkl"
        if not path.exists():
            raise FileNotFoundError(
                "tfidf.pkl not found. Run `python src/train.py` first."
            )
        with open(path, "rb") as f:
            _cache["tfidf"] = pickle.load(f)
        logger.info("Loaded TF-IDF vectorizer.")
    return _cache["tfidf"]


def _load_sklearn_model(key: str):
    """Load and cache a scikit-learn model pickle."""
    if key not in _cache:
        path = MODELS_DIR / f"{key}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"{key}.pkl not found. Run `python src/train.py` first."
            )
        with open(path, "rb") as f:
            _cache[key] = pickle.load(f)
        logger.info("Loaded %s model.", key)
    return _cache[key]


def _load_lstm():
    """
    Load and cache the Keras LSTM model and its TextVectorization layer.

    Training saves `lstm_vocab.pkl` (the vocabulary list from TextVectorization).
    We reconstruct a TextVectorization layer from that vocab at inference time.
    """
    if "lstm_model" not in _cache:
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow is required for the LSTM model.")

        keras_path = MODELS_DIR / "lstm_model.keras"
        h5_path    = MODELS_DIR / "lstm_model.h5"
        vocab_path = MODELS_DIR / "lstm_vocab.pkl"

        if keras_path.exists():
            _cache["lstm_model"] = tf.keras.models.load_model(str(keras_path))
        elif h5_path.exists():
            _cache["lstm_model"] = tf.keras.models.load_model(str(h5_path))
        else:
            raise FileNotFoundError(
                "LSTM model not found. Run `python src/train.py` first."
            )

        if not vocab_path.exists():
            raise FileNotFoundError(
                "lstm_vocab.pkl not found. Run `python src/train.py` first."
            )
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)

        # Reconstruct TextVectorization layer from the saved vocabulary
        MAX_WORDS = 15_000
        MAX_LEN   = 150
        vectorize_layer = tf.keras.layers.TextVectorization(
            max_tokens=MAX_WORDS,
            output_mode="int",
            output_sequence_length=MAX_LEN,
        )
        # set_vocabulary expects the vocab WITHOUT the mask/OOV tokens
        # (TextVectorization.get_vocabulary() includes them at [0] and [1])
        vectorize_layer.set_vocabulary(vocab[2:])  # strip '' and '[UNK]'
        _cache["lstm_vectorizer"] = vectorize_layer

        logger.info("Loaded LSTM model + reconstructed TextVectorization layer.")
    return _cache["lstm_model"], _cache["lstm_vectorizer"]


def _load_transformer(key: str, model_dir: Path):
    """Load and cache a HuggingFace classification pipeline."""
    if key not in _cache:
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError:
            raise ImportError("transformers is required for BERT models.")

        if not model_dir.exists():
            raise FileNotFoundError(
                f"{model_dir} not found. Run `python src/train.py` first."
            )

        _cache[key] = hf_pipeline(
            "text-classification",
            model=str(model_dir),
            tokenizer=str(model_dir),
            device=-1,  # CPU; change to 0 for GPU
            truncation=True,
            max_length=128,
        )
        logger.info("Loaded %s pipeline.", key)
    return _cache[key]


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    """Full output of a single classification request."""

    original_message: str
    translated_message: str
    detected_language: str
    language_code: str
    language_flag: str
    was_translated: bool
    cleaned_message: str
    label: str                  # "spam" | "ham"
    confidence: float           # 0.0 – 1.0
    model_used: str
    token_highlights: List[Tuple[str, float]] = field(default_factory=list)
    inference_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_message": self.original_message,
            "translated_message": self.translated_message,
            "detected_language": self.detected_language,
            "language_code": self.language_code,
            "language_flag": self.language_flag,
            "was_translated": self.was_translated,
            "cleaned_message": self.cleaned_message,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "model_used": self.model_used,
            "token_highlights": self.token_highlights,
            "inference_time_ms": round(self.inference_time_ms, 3),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Individual model predictors
# ──────────────────────────────────────────────────────────────────────────────

def _predict_sklearn(key: str, cleaned_text: str) -> Tuple[str, float, float]:
    """Run prediction on a classical TF-IDF + sklearn model."""
    vectorizer = _load_tfidf()
    model = _load_sklearn_model(key)

    vec = vectorizer.transform([cleaned_text])
    t0 = time.perf_counter()
    pred_label = model.predict(vec)[0]
    elapsed = (time.perf_counter() - t0) * 1000

    proba = None
    try:
        proba = model.predict_proba(vec)[0]
        confidence = proba[pred_label]
    except AttributeError:
        confidence = 1.0 if pred_label == 1 else 0.0

    label = "spam" if pred_label == 1 else "ham"
    return label, confidence, elapsed


def _predict_lstm(raw_text: str) -> Tuple[str, float, float]:
    """Run prediction using the Bidirectional LSTM + TextVectorization."""
    import tensorflow as tf

    lstm_model, vectorize_layer = _load_lstm()
    cleaned = clean_text(raw_text)

    # TextVectorization expects a string tensor
    padded = vectorize_layer(tf.constant([cleaned])).numpy()  # shape (1, 150)

    t0 = time.perf_counter()
    prob = float(lstm_model.predict(padded, verbose=0)[0][0])
    elapsed = (time.perf_counter() - t0) * 1000

    label = "spam" if prob >= 0.5 else "ham"
    confidence = prob if label == "spam" else 1 - prob
    return label, confidence, elapsed


def _predict_transformer(key: str, model_dir: Path, text: str) -> Tuple[str, float, float]:
    """Run prediction using a HuggingFace text-classification pipeline."""
    pipe = _load_transformer(key, model_dir)

    t0 = time.perf_counter()
    result = pipe(text[:512])[0]  # truncate to model max
    elapsed = (time.perf_counter() - t0) * 1000

    # HuggingFace uses "LABEL_0"=ham, "LABEL_1"=spam
    raw_label = result["label"]
    score = float(result["score"])

    if raw_label == "LABEL_1":
        label = "spam"
        confidence = score
    else:
        label = "ham"
        confidence = score

    return label, confidence, elapsed


# ──────────────────────────────────────────────────────────────────────────────
# Main predict function
# ──────────────────────────────────────────────────────────────────────────────

def predict(
    text: str,
    model_name: str = "Naive Bayes",
    save_to_db: bool = True,
    top_n_highlights: int = 10,
) -> PredictionResult:
    """
    Classify *text* as spam or ham using the chosen model.

    Parameters
    ----------
    text            : raw input message (any language)
    model_name      : one of the display names in MODEL_DISPLAY_NAMES
    save_to_db      : whether to persist the result to SQLite
    top_n_highlights: number of token importance weights to return

    Returns
    -------
    PredictionResult

    Notes
    -----
    * Language detection and translation happen automatically.
    * For non-English inputs, the mBERT model is preferred if the user chose
      one of the English-only models.
    * Results are saved to the database by default.
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    # ── Step 1: Language detection + translation ──────────────────────────────
    trans: TranslationResult = detect_and_translate(text)
    text_for_classification = trans.translated

    # Override model to mBERT for non-English if user picked classical/LSTM
    effective_model = model_name
    if trans.language_code not in ("en",) and model_name not in ("DistilBERT", "Multilingual BERT"):
        mbert_dir = MODELS_DIR / "mbert"
        if mbert_dir.exists():
            effective_model = "Multilingual BERT"
            logger.info(
                "Non-English input detected (%s) — switching to mBERT.", trans.language
            )

    # ── Step 2: Clean text ────────────────────────────────────────────────────
    cleaned = clean_text(text_for_classification)

    # ── Step 3: Classification ────────────────────────────────────────────────
    model_key = MODEL_DISPLAY_NAMES.get(effective_model, "naive_bayes")

    if model_key in ("naive_bayes", "logistic_regression", "svm"):
        label, confidence, inf_ms = _predict_sklearn(model_key, cleaned)

    elif model_key == "lstm":
        label, confidence, inf_ms = _predict_lstm(text_for_classification)

    elif model_key == "distilbert":
        label, confidence, inf_ms = _predict_transformer(
            "distilbert", MODELS_DIR / "distilbert", text_for_classification
        )

    elif model_key == "mbert":
        label, confidence, inf_ms = _predict_transformer(
            "mbert", MODELS_DIR / "mbert", trans.original  # use original for multilingual
        )

    else:
        raise ValueError(f"Unknown model: {effective_model}")

    # ── Step 4: Token highlights (TF-IDF models only) ────────────────────────
    highlights: List[Tuple[str, float]] = []
    try:
        vectorizer = _load_tfidf()
        highlights = get_token_weights(text_for_classification, vectorizer, top_n=top_n_highlights)
    except Exception:
        pass  # silently skip if vectorizer not available

    # ── Step 5: Build result ──────────────────────────────────────────────────
    result = PredictionResult(
        original_message=trans.original,
        translated_message=trans.translated if trans.was_translated else trans.original,
        detected_language=trans.language,
        language_code=trans.language_code,
        language_flag=trans.language_flag,
        was_translated=trans.was_translated,
        cleaned_message=cleaned,
        label=label,
        confidence=confidence,
        model_used=effective_model,
        token_highlights=highlights,
        inference_time_ms=inf_ms,
    )

    # ── Step 6: Persist to DB ─────────────────────────────────────────────────
    if save_to_db:
        try:
            from database.db import save_prediction
            from datetime import datetime
            save_prediction({
                "original_message": result.original_message,
                "translated_message": result.translated_message if result.was_translated else None,
                "detected_language": result.detected_language,
                "cleaned_message": result.cleaned_message,
                "label": result.label,
                "confidence": result.confidence,
                "model_used": result.model_used,
                "timestamp": datetime.utcnow(),
            })
        except Exception as exc:
            logger.warning("DB save failed: %s", exc)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────

def get_available_models() -> List[str]:
    """
    Return display names of models whose files exist on disk.
    """
    available = []

    # TF-IDF based
    if (MODELS_DIR / "tfidf.pkl").exists():
        for name, key in [
            ("Naive Bayes", "naive_bayes"),
            ("Logistic Regression", "logistic_regression"),
            ("SVM", "svm"),
        ]:
            if (MODELS_DIR / f"{key}.pkl").exists():
                available.append(name)

    # LSTM — training saves lstm_vocab.pkl (TextVectorization vocabulary)
    if (MODELS_DIR / "lstm_model.keras").exists() or (MODELS_DIR / "lstm_model.h5").exists():
        if (MODELS_DIR / "lstm_vocab.pkl").exists():
            available.append("LSTM")

    # Transformers
    if (MODELS_DIR / "distilbert").exists():
        available.append("DistilBERT")
    if (MODELS_DIR / "mbert").exists():
        available.append("Multilingual BERT")

    if not available:
        # No trained models yet — return all names so UI stays functional
        return list(MODEL_DISPLAY_NAMES.keys())

    return available


def load_models() -> None:
    """
    Pre-load all available models into memory at startup.
    Call this once from the API / Streamlit app to reduce first-request latency.
    """
    logger.info("Pre-loading models into memory …")
    for name in get_available_models():
        key = MODEL_DISPLAY_NAMES.get(name, "")
        try:
            if key in ("naive_bayes", "logistic_regression", "svm"):
                _load_tfidf()
                _load_sklearn_model(key)
            elif key == "lstm":
                _load_lstm()
            elif key == "distilbert":
                _load_transformer("distilbert", MODELS_DIR / "distilbert")
            elif key == "mbert":
                _load_transformer("mbert", MODELS_DIR / "mbert")
        except Exception as exc:
            logger.warning("Could not pre-load %s: %s", name, exc)
    logger.info("Model pre-loading complete.")
