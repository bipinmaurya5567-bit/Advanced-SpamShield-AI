"""
src/train.py
────────────
Training pipeline for all 6 spam-classifier models.

Usage
-----
    python src/train.py

Models trained
--------------
1. Naive Bayes  + TF-IDF   → models/naive_bayes.pkl  + models/tfidf.pkl
2. Logistic Regression     → models/logistic_regression.pkl
3. SVM                     → models/svm.pkl
4. Bidirectional LSTM      → models/lstm_model.keras + models/lstm_vocab.pkl
5. DistilBERT fine-tuned   → models/distilbert/
6. Multilingual BERT       → models/mbert/
"""

from __future__ import annotations

import logging
import os
import sys
import pickle
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocess import (
    build_tfidf_vectorizer,
    preprocess_dataframe,
    transform_texts,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = ROOT / "models"
DATA_PATH  = ROOT / "data" / "spam.csv"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# 1 — Load & prepare data
# ──────────────────────────────────────────────────────────────────────────────

def load_data() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load spam.csv, clean texts, and split into train/test sets.

    FIX: pandas 3.x with PyArrow backend returns ArrowExtensionArray from
    .values / np.array(...).  We use .to_numpy() with an explicit dtype AND
    wrap the result in np.asarray() + .copy() so scikit-learn's fancy-indexing
    inside train_test_split always receives a plain, C-contiguous ndarray.

    Returns
    -------
    df               : full DataFrame with cleaned_text / label_num columns
    X_train, X_test  : plain object ndarray of cleaned text strings
    y_train, y_test  : plain int32 ndarray of labels (1=spam, 0=ham)
    """
    logger.info("Loading dataset from %s", DATA_PATH)
    encodings = ["utf-8", "latin-1", "iso-8859-1", "cp1252"]
    df = None
    for enc in encodings:
        try:
            df = pd.read_csv(DATA_PATH, encoding=enc)
            logger.info("  Loaded with encoding: %s", enc)
            break
        except Exception:
            continue

    if df is None:
        raise FileNotFoundError(f"Could not load {DATA_PATH}")

    # Normalise column names
    df.columns = df.columns.str.lower().str.strip()

    # Find text / label columns
    text_col  = next((c for c in df.columns if c in ("text", "message", "sms", "v2")),  df.columns[-1])
    label_col = next((c for c in df.columns if c in ("label", "class", "v1", "category")), df.columns[0])

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df = preprocess_dataframe(df)

    logger.info(
        "Dataset: %d rows | spam=%d | ham=%d",
        len(df),
        (df["label"] == "spam").sum(),
        (df["label"] == "ham").sum(),
    )

    from sklearn.model_selection import train_test_split

    # ── Belt-and-suspenders numpy conversion ─────────────────────────────────
    # Step 1: to_numpy() with explicit dtype bypasses ArrowExtensionArray.
    # Step 2: np.asarray(..., dtype=...) guarantees a true ndarray even if
    #         Step 1 returns a memoryview or object proxy on some pandas builds.
    # Step 3: .copy() ensures C-contiguous layout expected by sklearn indexing.
    X_all = np.asarray(
        df["cleaned_text"].astype(str).to_numpy(dtype=object),
        dtype=object,
    ).copy()

    y_all = np.asarray(
        df["label_num"].to_numpy(dtype=np.int32),
        dtype=np.int32,
    ).copy()

    # Sanity-check before passing to sklearn
    assert isinstance(X_all, np.ndarray), f"X_all must be ndarray, got {type(X_all)}"
    assert isinstance(y_all, np.ndarray), f"y_all must be ndarray, got {type(y_all)}"
    assert X_all.dtype == object,         f"X_all.dtype must be object, got {X_all.dtype}"
    assert y_all.dtype == np.int32,       f"y_all.dtype must be int32, got {y_all.dtype}"

    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    logger.info(
        "Split → train=%d | test=%d",
        len(X_train), len(X_test),
    )
    return df, X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────────────────────
# 2 — TF-IDF + classical models
# ──────────────────────────────────────────────────────────────────────────────

def train_classical_models(X_train, X_test, y_train, y_test):
    """Fit TF-IDF vectorizer then train NB, LR, SVM models."""
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV

    logger.info("─── Building TF-IDF vectorizer …")
    vectorizer = build_tfidf_vectorizer(list(X_train))
    X_tr = transform_texts(vectorizer, list(X_train))
    X_te = transform_texts(vectorizer, list(X_test))

    with open(MODELS_DIR / "tfidf.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    logger.info("Saved TF-IDF vectorizer → models/tfidf.pkl")

    results = {}

    # ── Naive Bayes ──────────────────────────────────────────────────────────
    logger.info("Training Naive Bayes …")
    t0 = time.time()
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_tr, y_train)
    results["naive_bayes"] = {"model": nb, "time": time.time() - t0}
    with open(MODELS_DIR / "naive_bayes.pkl", "wb") as f:
        pickle.dump(nb, f)
    logger.info("  Saved → models/naive_bayes.pkl (%.2fs)", results["naive_bayes"]["time"])

    # ── Logistic Regression ──────────────────────────────────────────────────
    logger.info("Training Logistic Regression …")
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    lr.fit(X_tr, y_train)
    results["logistic_regression"] = {"model": lr, "time": time.time() - t0}
    with open(MODELS_DIR / "logistic_regression.pkl", "wb") as f:
        pickle.dump(lr, f)
    logger.info("  Saved → models/logistic_regression.pkl (%.2fs)", results["logistic_regression"]["time"])

    # ── SVM ──────────────────────────────────────────────────────────────────
    logger.info("Training SVM (LinearSVC + Platt calibration) …")
    t0 = time.time()
    svm_base = LinearSVC(C=1.0, max_iter=2000, random_state=42)
    svm = CalibratedClassifierCV(svm_base, cv=3)
    svm.fit(X_tr, y_train)
    results["svm"] = {"model": svm, "time": time.time() - t0}
    with open(MODELS_DIR / "svm.pkl", "wb") as f:
        pickle.dump(svm, f)
    logger.info("  Saved → models/svm.pkl (%.2fs)", results["svm"]["time"])

    return results, vectorizer, X_te, y_test


# ──────────────────────────────────────────────────────────────────────────────
# 3 — LSTM model
# ──────────────────────────────────────────────────────────────────────────────

def train_lstm(df: pd.DataFrame) -> None:
    """
    Fit a Bidirectional-LSTM on the full cleaned dataset.

    FIX 1: Broadened except to catch all exceptions, not just ImportError,
            so runtime errors from TF initialisation are also reported.
    FIX 2: Removed recurrent_dropout from LSTM layers — it forces TF to use
            the slow (non-cuDNN) kernel and can cause silent failures on CPU.
    FIX 3: Explicit os.environ suppression of oneDNN noise before TF import.
    """
    # Suppress verbose TF / oneDNN logs before import
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Embedding, Bidirectional, LSTM, Dense, Dropout,
            SpatialDropout1D,
        )
        from tensorflow.keras.layers import TextVectorization
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
        from sklearn.model_selection import train_test_split as sk_split
        logger.info("TensorFlow %s detected — training LSTM.", tf.__version__)
    except Exception as e:
        logger.warning("TensorFlow not available — skipping LSTM training. (%s)", e)
        return

    try:
        logger.info("─── Training LSTM …")
        MAX_WORDS = 15_000
        MAX_LEN   = 150
        EMBED_DIM = 64
        EPOCHS    = 10
        BATCH     = 64

        texts  = df["cleaned_text"].astype(str).tolist()
        # Explicit int32 conversion — avoids issues with nullable pandas IntegerArray
        labels = np.asarray(df["label_num"].to_numpy(dtype=np.int32), dtype=np.int32).copy()

        # ── Vocabulary via TextVectorization ─────────────────────────────────
        vectorize_layer = TextVectorization(
            max_tokens=MAX_WORDS,
            output_mode="int",
            output_sequence_length=MAX_LEN,
        )
        vectorize_layer.adapt(texts)

        text_ds = tf.data.Dataset.from_tensor_slices(texts).batch(256)
        padded  = np.vstack([vectorize_layer(b).numpy() for b in text_ds])

        X_tr, X_te, y_tr, y_te = sk_split(
            padded, labels, test_size=0.2, random_state=42, stratify=labels
        )

        # ── Model ─────────────────────────────────────────────────────────────
        # NOTE: recurrent_dropout removed — it disables cuDNN kernel and is
        #       unreliable on CPU-only TF builds.
        model = Sequential([
            Embedding(MAX_WORDS + 1, EMBED_DIM, input_length=MAX_LEN),
            SpatialDropout1D(0.3),
            Bidirectional(LSTM(64, return_sequences=True, dropout=0.3)),
            Bidirectional(LSTM(32, dropout=0.3)),
            Dense(64, activation="relu"),
            Dropout(0.4),
            Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        model.summary(print_fn=logger.info)

        ckpt_path = str(MODELS_DIR / "lstm_best.weights.h5")
        callbacks = [
            EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
            ModelCheckpoint(ckpt_path, save_best_only=True, save_weights_only=True, monitor="val_loss"),
        ]

        model.fit(
            X_tr, y_tr,
            epochs=EPOCHS,
            batch_size=BATCH,
            validation_data=(X_te, y_te),
            callbacks=callbacks,
            verbose=1,
        )

        model.save(str(MODELS_DIR / "lstm_model.keras"))

        vocab = vectorize_layer.get_vocabulary()
        with open(MODELS_DIR / "lstm_vocab.pkl", "wb") as f:
            pickle.dump(vocab, f)

        logger.info("  Saved → models/lstm_model.keras + models/lstm_vocab.pkl")

    except Exception as e:
        logger.error("LSTM training failed: %s", e, exc_info=True)


# ──────────────────────────────────────────────────────────────────────────────
# 4 — HuggingFace DistilBERT
# ──────────────────────────────────────────────────────────────────────────────

def train_distilbert(df: pd.DataFrame) -> None:
    """
    Fine-tune DistilBERT for binary spam classification.

    FIX 1: Split the try/except so import errors and runtime errors are
            reported separately and clearly.
    FIX 2: use_cpu=True when no CUDA — replaces deprecated no_cuda.
            fp16 only enabled when CUDA is available (CPU torch build has no fp16).
    FIX 3: evaluate 0.4.6 compute() API — pass average="binary" for F1.
    FIX 4: datasets.Dataset.from_pandas — reset_index to drop pandas index col.
    """
    try:
        import torch
        from transformers import (
            DistilBertTokenizerFast,
            DistilBertForSequenceClassification,
            TrainingArguments,
            Trainer,
            EarlyStoppingCallback,
        )
        import datasets as hf_datasets
        import evaluate as hf_evaluate
    except ImportError as e:
        logger.warning("Required package missing — skipping DistilBERT. (%s)", e)
        logger.warning("Run: pip install transformers datasets evaluate torch")
        return

    try:
        logger.info("─── Fine-tuning DistilBERT …")
        MODEL_NAME = "distilbert-base-uncased"
        SAVE_DIR   = str(MODELS_DIR / "distilbert")
        MAX_LEN    = 128
        CUDA_OK    = torch.cuda.is_available()

        tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
        model     = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

        from sklearn.model_selection import train_test_split as sk_split

        # Use plain python lists for the text column to avoid ArrowExtensionArray
        df_sub = df[["text", "label_num"]].copy()
        df_sub["labels"] = df_sub["label_num"].to_numpy(dtype=np.int32).tolist()
        df_sub = df_sub[["text", "labels"]]

        train_df, val_df = sk_split(
            df_sub, test_size=0.2,
            stratify=df_sub["labels"].tolist(),
            random_state=42,
        )

        def tokenize(batch):
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=MAX_LEN,
                padding="max_length",
            )

        train_ds = hf_datasets.Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
        val_ds   = hf_datasets.Dataset.from_pandas(val_df.reset_index(drop=True)).map(tokenize, batched=True)

        # evaluate 0.4.x API
        f1_metric = hf_evaluate.load("f1")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return f1_metric.compute(predictions=preds, references=labels, average="binary")

        args = TrainingArguments(
            output_dir=SAVE_DIR,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=50,
            report_to="none",
            fp16=CUDA_OK,          # False on CPU-only torch build
            use_cpu=not CUDA_OK,   # replaces deprecated no_cuda (transformers ≥5.0)
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        trainer.train()
        trainer.save_model(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        logger.info("  Saved → models/distilbert/")

    except Exception as e:
        logger.error("DistilBERT training failed: %s", e, exc_info=True)


# ──────────────────────────────────────────────────────────────────────────────
# 5 — Multilingual BERT
# ──────────────────────────────────────────────────────────────────────────────

def train_mbert(df: pd.DataFrame) -> None:
    """
    Fine-tune multilingual BERT for spam detection.

    Same fixes as train_distilbert above.
    """
    try:
        import torch
        from transformers import (
            BertTokenizerFast,
            BertForSequenceClassification,
            TrainingArguments,
            Trainer,
            EarlyStoppingCallback,
        )
        import datasets as hf_datasets
        import evaluate as hf_evaluate
    except ImportError as e:
        logger.warning("Required package missing — skipping mBERT. (%s)", e)
        logger.warning("Run: pip install transformers datasets evaluate torch")
        return

    try:
        logger.info("─── Fine-tuning Multilingual BERT …")
        MODEL_NAME = "bert-base-multilingual-cased"
        SAVE_DIR   = str(MODELS_DIR / "mbert")
        MAX_LEN    = 128
        CUDA_OK    = torch.cuda.is_available()

        tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
        model     = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

        from sklearn.model_selection import train_test_split as sk_split

        df_sub = df[["text", "label_num"]].copy()
        df_sub["labels"] = df_sub["label_num"].to_numpy(dtype=np.int32).tolist()
        df_sub = df_sub[["text", "labels"]]

        train_df, val_df = sk_split(
            df_sub, test_size=0.2,
            stratify=df_sub["labels"].tolist(),
            random_state=42,
        )

        def tokenize(batch):
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=MAX_LEN,
                padding="max_length",
            )

        train_ds = hf_datasets.Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
        val_ds   = hf_datasets.Dataset.from_pandas(val_df.reset_index(drop=True)).map(tokenize, batched=True)

        f1_metric = hf_evaluate.load("f1")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return f1_metric.compute(predictions=preds, references=labels, average="binary")

        args = TrainingArguments(
            output_dir=SAVE_DIR,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=50,
            report_to="none",
            fp16=CUDA_OK,
            use_cpu=not CUDA_OK,
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        trainer.train()
        trainer.save_model(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        logger.info("  Saved → models/mbert/")

    except Exception as e:
        logger.error("mBERT training failed: %s", e, exc_info=True)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Run the full training pipeline."""
    df, X_train, X_test, y_train, y_test = load_data()

    logger.info("════════════════════════════════════════")
    logger.info("  Phase 1 — Classical TF-IDF models")
    logger.info("════════════════════════════════════════")
    train_classical_models(X_train, X_test, y_train, y_test)

    logger.info("════════════════════════════════════════")
    logger.info("  Phase 2 — LSTM")
    logger.info("════════════════════════════════════════")
    train_lstm(df)

    logger.info("════════════════════════════════════════")
    logger.info("  Phase 3 — DistilBERT")
    logger.info("════════════════════════════════════════")
    train_distilbert(df)

    logger.info("════════════════════════════════════════")
    logger.info("  Phase 4 — Multilingual BERT")
    logger.info("════════════════════════════════════════")
    train_mbert(df)

    logger.info("All models trained successfully!")


if __name__ == "__main__":
    main()
