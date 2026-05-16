"""
src/evaluate.py
───────────────
Evaluation utilities for all 6 spam classifier models.

Public API
----------
evaluate_model(name, y_true, y_pred, y_prob) → dict
evaluate_all_models(df)                        → list[dict]
plot_roc_curves(results)                       → plotly.Figure
plot_confusion_matrix(result)                  → plotly.Figure
plot_metrics_comparison(results)               → plotly.Figure
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Metrics helper
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    inference_time_ms: float = 0.0,
    model_size_mb: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute classification metrics for one model.

    Parameters
    ----------
    name             : model label (e.g. "Naive Bayes")
    y_true           : ground-truth binary labels
    y_pred           : predicted binary labels
    y_prob           : predicted probabilities for the positive class
    inference_time_ms: average inference time in milliseconds
    model_size_mb    : on-disk model size in megabytes

    Returns
    -------
    dict with keys: name, accuracy, precision, recall, f1,
                    roc_auc, y_true, y_prob, confusion_matrix,
                    inference_time_ms, model_size_mb
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
    )

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    auc = None
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            auc = None

    return {
        "name": name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "y_true": y_true.tolist() if isinstance(y_true, np.ndarray) else y_true,
        "y_prob": y_prob.tolist() if isinstance(y_prob, np.ndarray) and y_prob is not None else y_prob,
        "confusion_matrix": cm,
        "inference_time_ms": round(inference_time_ms, 3),
        "model_size_mb": round(model_size_mb, 2),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Evaluate all models on held-out data
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_all_models(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Evaluate every saved model on a 20% stratified test split.

    Parameters
    ----------
    df : pd.DataFrame with 'cleaned_text', 'text', 'label_num' columns

    Returns
    -------
    list of result dicts from :func:`evaluate_model`.
    """
    import pickle
    from sklearn.model_selection import train_test_split

    MODELS_DIR = ROOT / "models"
    results: List[Dict[str, Any]] = []

    # Safe numpy extraction — avoids PyArrow ArrowExtensionArray TypeError
    X_all = np.asarray(df["cleaned_text"].astype(str).to_numpy(dtype=object), dtype=object).copy()
    y_all = np.asarray(df["label_num"].to_numpy(dtype=np.int32), dtype=np.int32).copy()
    X_raw = np.asarray(df["text"].astype(str).to_numpy(dtype=object), dtype=object).copy()

    _, X_test, _, y_test = train_test_split(
        X_all, y_all,
        test_size=0.2, random_state=42, stratify=y_all,
    )

    _, X_test_raw, _, _ = train_test_split(
        X_raw, y_all,
        test_size=0.2, random_state=42, stratify=y_all,
    )

    # ── TF-IDF vectorizer ────────────────────────────────────────────────────
    tfidf_path = MODELS_DIR / "tfidf.pkl"
    vectorizer = None
    if tfidf_path.exists():
        with open(tfidf_path, "rb") as f:
            vectorizer = pickle.load(f)
        X_tfidf = vectorizer.transform(list(X_test))
    else:
        logger.warning("tfidf.pkl not found — skipping TF-IDF models.")

    # ── Classical models ──────────────────────────────────────────────────────
    classical = {
        "Naive Bayes": MODELS_DIR / "naive_bayes.pkl",
        "Logistic Regression": MODELS_DIR / "logistic_regression.pkl",
        "SVM": MODELS_DIR / "svm.pkl",
    }

    for display_name, path in classical.items():
        if not path.exists() or vectorizer is None:
            logger.warning("%s model file not found, skipping.", display_name)
            continue
        with open(path, "rb") as f:
            model = pickle.load(f)

        t0 = time.perf_counter()
        y_pred = model.predict(X_tfidf)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / len(y_test)

        try:
            y_prob = model.predict_proba(X_tfidf)[:, 1]
        except AttributeError:
            y_prob = None

        size_mb = os.path.getsize(path) / 1e6

        results.append(
            evaluate_model(
                display_name, y_test, y_pred, y_prob,
                inference_time_ms=elapsed_ms, model_size_mb=size_mb,
            )
        )
        logger.info("Evaluated %s — F1=%.4f", display_name, results[-1]["f1"])

    # ── LSTM ─────────────────────────────────────────────────────────────────
    lstm_path  = MODELS_DIR / "lstm_model.keras"
    vocab_path = MODELS_DIR / "lstm_vocab.pkl"
    if lstm_path.exists() and vocab_path.exists():
        try:
            import tensorflow as tf

            with open(vocab_path, "rb") as f:
                vocab = pickle.load(f)

            # Reconstruct TextVectorization from saved vocabulary
            MAX_WORDS = 15_000
            MAX_LEN   = 150
            vectorize_layer = tf.keras.layers.TextVectorization(
                max_tokens=MAX_WORDS,
                output_mode="int",
                output_sequence_length=MAX_LEN,
            )
            vectorize_layer.set_vocabulary(vocab[2:])  # strip '' and '[UNK]'

            lstm_model = tf.keras.models.load_model(str(lstm_path))

            # Vectorise in batches to avoid OOM
            texts_list = list(X_test)
            padded_list = []
            batch_size = 256
            for i in range(0, len(texts_list), batch_size):
                batch = tf.constant(texts_list[i:i + batch_size])
                padded_list.append(vectorize_layer(batch).numpy())
            padded = np.vstack(padded_list)

            t0 = time.perf_counter()
            y_prob_lstm = lstm_model.predict(padded, verbose=0, batch_size=64).flatten()
            elapsed_ms = (time.perf_counter() - t0) * 1000 / len(y_test)
            y_pred_lstm = (y_prob_lstm >= 0.5).astype(int)

            size_mb = os.path.getsize(lstm_path) / 1e6

            results.append(
                evaluate_model(
                    "LSTM", y_test, y_pred_lstm, y_prob_lstm,
                    inference_time_ms=elapsed_ms, model_size_mb=size_mb,
                )
            )
            logger.info("Evaluated LSTM — F1=%.4f", results[-1]["f1"])
        except Exception as e:
            logger.error("LSTM evaluation failed: %s", e)
    else:
        logger.warning("LSTM model files not found, skipping.")

    # ── DistilBERT ────────────────────────────────────────────────────────────
    distilbert_dir = MODELS_DIR / "distilbert"
    if distilbert_dir.exists():
        try:
            from transformers import pipeline as hf_pipeline

            pipe = hf_pipeline(
                "text-classification",
                model=str(distilbert_dir),
                tokenizer=str(distilbert_dir),
                device=-1,
                truncation=True,
                max_length=128,
            )
            t0 = time.perf_counter()
            preds_raw = pipe(list(X_test_raw), batch_size=32)
            elapsed_ms = (time.perf_counter() - t0) * 1000 / len(y_test)

            label_map = {"LABEL_1": 1, "LABEL_0": 0}
            y_pred_db = np.array([label_map.get(p["label"], 0) for p in preds_raw])
            y_prob_db = np.array([
                p["score"] if label_map.get(p["label"]) == 1 else 1 - p["score"]
                for p in preds_raw
            ])

            import glob
            db_size = sum(
                os.path.getsize(fp) for fp in glob.glob(str(distilbert_dir / "**"), recursive=True)
                if os.path.isfile(fp)
            ) / 1e6

            results.append(
                evaluate_model(
                    "DistilBERT", y_test, y_pred_db, y_prob_db,
                    inference_time_ms=elapsed_ms, model_size_mb=db_size,
                )
            )
            logger.info("Evaluated DistilBERT — F1=%.4f", results[-1]["f1"])
        except Exception as e:
            logger.error("DistilBERT evaluation failed: %s", e)
    else:
        logger.warning("DistilBERT model directory not found, skipping.")

    # ── mBERT ─────────────────────────────────────────────────────────────────
    mbert_dir = MODELS_DIR / "mbert"
    if mbert_dir.exists():
        try:
            from transformers import pipeline as hf_pipeline

            pipe = hf_pipeline(
                "text-classification",
                model=str(mbert_dir),
                tokenizer=str(mbert_dir),
                device=-1,
                truncation=True,
                max_length=128,
            )
            t0 = time.perf_counter()
            preds_raw = pipe(list(X_test_raw), batch_size=32)
            elapsed_ms = (time.perf_counter() - t0) * 1000 / len(y_test)

            label_map = {"LABEL_1": 1, "LABEL_0": 0}
            y_pred_mb = np.array([label_map.get(p["label"], 0) for p in preds_raw])
            y_prob_mb = np.array([
                p["score"] if label_map.get(p["label"]) == 1 else 1 - p["score"]
                for p in preds_raw
            ])

            import glob
            mb_size = sum(
                os.path.getsize(fp) for fp in glob.glob(str(mbert_dir / "**"), recursive=True)
                if os.path.isfile(fp)
            ) / 1e6

            results.append(
                evaluate_model(
                    "Multilingual BERT", y_test, y_pred_mb, y_prob_mb,
                    inference_time_ms=elapsed_ms, model_size_mb=mb_size,
                )
            )
            logger.info("Evaluated mBERT — F1=%.4f", results[-1]["f1"])
        except Exception as e:
            logger.error("mBERT evaluation failed: %s", e)
    else:
        logger.warning("mBERT directory not found, skipping.")

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Plotly chart builders
# ──────────────────────────────────────────────────────────────────────────────

def plot_metrics_comparison(results: List[Dict[str, Any]]):
    """
    Side-by-side grouped bar chart comparing Accuracy, Precision, Recall, F1
    across all evaluated models.
    """
    import plotly.graph_objects as go

    names = [r["name"] for r in results]
    metrics = ["accuracy", "precision", "recall", "f1"]
    colors = ["#6366f1", "#22d3ee", "#4ade80", "#f59e0b"]

    fig = go.Figure()
    for metric, color in zip(metrics, colors):
        fig.add_trace(go.Bar(
            name=metric.capitalize(),
            x=names,
            y=[r[metric] for r in results],
            marker_color=color,
            text=[f"{r[metric]:.3f}" for r in results],
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        title="Model Performance Comparison",
        xaxis_title="Model",
        yaxis_title="Score",
        yaxis_range=[0, 1.1],
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
    )
    return fig


def plot_roc_curves(results: List[Dict[str, Any]]):
    """
    Overlaid ROC curves for all models with AUC annotations.
    """
    import plotly.graph_objects as go
    from sklearn.metrics import roc_curve

    fig = go.Figure()
    colors = ["#6366f1", "#22d3ee", "#4ade80", "#f59e0b", "#f43f5e", "#a78bfa"]

    for result, color in zip(results, colors * 5):
        if result.get("y_prob") is None:
            continue
        y_true = np.array(result["y_true"])
        y_prob = np.array(result["y_prob"])
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = result.get("roc_auc", 0.0) or 0.0
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode="lines",
                name=f"{result['name']} (AUC={auc:.3f})",
                line=dict(color=color, width=2),
            ))
        except Exception:
            pass

    # Diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(dash="dash", color="gray", width=1),
    ))

    fig.update_layout(
        title="ROC Curves — All Models",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_dark",
        height=500,
        legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99),
    )
    return fig


def plot_confusion_matrix(result: Dict[str, Any]):
    """
    Heatmap confusion matrix for a single model result.
    """
    import plotly.figure_factory as ff

    cm = result["confusion_matrix"]
    labels = ["Ham", "Spam"]

    fig = ff.create_annotated_heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale="Viridis",
        showscale=True,
    )
    fig.update_layout(
        title=f"Confusion Matrix — {result['name']}",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        template="plotly_dark",
        height=400,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def build_comparison_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Return a formatted DataFrame summarising all model results.
    Highlights the best model per metric.
    """
    rows = []
    for r in results:
        rows.append({
            "Model": r["name"],
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1 Score": r["f1"],
            "ROC-AUC": r.get("roc_auc") or "N/A",
            "Inference (ms/sample)": r.get("inference_time_ms", "N/A"),
            "Model Size (MB)": r.get("model_size_mb", "N/A"),
        })
    return pd.DataFrame(rows)


def best_model_recommendation(results: List[Dict[str, Any]]) -> str:
    """
    Return a human-readable recommendation for the best overall model.
    """
    if not results:
        return "No models evaluated yet."

    best = max(results, key=lambda r: r["f1"])
    runner_up = sorted(results, key=lambda r: r["f1"], reverse=True)
    reason = (
        f"**{best['name']}** achieves the highest F1 score of **{best['f1']:.4f}** "
        f"with Accuracy={best['accuracy']:.4f}, Precision={best['precision']:.4f}, "
        f"Recall={best['recall']:.4f}."
    )
    if best.get("inference_time_ms"):
        fastest = min(results, key=lambda r: r.get("inference_time_ms") or 9999)
        if fastest["name"] != best["name"]:
            reason += (
                f" For latency-critical deployments, **{fastest['name']}** "
                f"is {fastest['inference_time_ms']:.2f} ms/sample."
            )
    return reason
