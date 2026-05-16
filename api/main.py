"""
api/main.py
───────────
FastAPI REST backend for the Spam Message Classifier.

Endpoints
---------
POST /predict        — classify a message
GET  /models         — list available models with metadata
GET  /health         — service health-check
GET  /history        — paginated prediction history with filters
GET  /stats          — aggregated analytics
GET  /export         — download predictions as CSV
DELETE /history      — clear prediction history

Usage
-----
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import io

from src.predict import (
    predict,
    get_available_models,
    load_models,
    MODEL_DISPLAY_NAMES,
)
from database.db import (
    get_all_predictions,
    get_predictions_by_label,
    get_predictions_by_date,
    get_model_usage_stats,
    get_language_stats,
    export_to_csv,
    clear_history,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Spam Message Classifier API",
    description=(
        "Production-ready REST API for classifying spam messages using six AI models: "
        "Naive Bayes, Logistic Regression, SVM, LSTM, DistilBERT, and Multilingual BERT. "
        "Supports 40+ languages via automatic detection and translation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    """Pre-load models at server startup to reduce first-request latency."""
    logger.info("Warming up models …")
    try:
        load_models()
    except Exception as exc:
        logger.warning("Model pre-load warning: %s", exc)


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ──────────────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Request body for POST /predict."""

    message: str = Field(..., min_length=1, max_length=10_000, description="The text message to classify.")
    model: str = Field("Naive Bayes", description="Model name (e.g. 'Naive Bayes', 'DistilBERT').")
    save_to_db: bool = Field(True, description="Whether to persist the result in the database.")
    top_n_highlights: int = Field(10, ge=1, le=50, description="Number of token highlights to return.")

    model_config = {"json_schema_extra": {"example": {
        "message": "Congratulations! You've won a free iPhone. Click here to claim now!",
        "model": "Naive Bayes",
        "save_to_db": True,
        "top_n_highlights": 10,
    }}}


class PredictResponse(BaseModel):
    """Response body for POST /predict."""

    original_message: str
    translated_message: str
    detected_language: str
    language_code: str
    language_flag: str
    was_translated: bool
    cleaned_message: str
    label: str
    confidence: float
    model_used: str
    token_highlights: List[List[Any]]
    inference_time_ms: float


class ModelInfo(BaseModel):
    name: str
    description: str
    available: bool
    type: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    timestamp: str


class StatsResponse(BaseModel):
    total_predictions: int
    spam_count: int
    ham_count: int
    spam_percentage: float
    model_usage: Dict[str, int]
    language_distribution: Dict[str, int]


# ──────────────────────────────────────────────────────────────────────────────
# POST /predict
# ──────────────────────────────────────────────────────────────────────────────

@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classify a message",
    tags=["Prediction"],
)
async def predict_endpoint(request: PredictRequest):
    """
    Classify a text message as **spam** or **ham**.

    - Automatically detects the input language.
    - Translates non-English messages before classification.
    - Uses mBERT automatically for non-English inputs when a classical model is selected.
    - Saves every result to the SQLite database (unless disabled).
    """
    if request.model not in MODEL_DISPLAY_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{request.model}'. Available: {list(MODEL_DISPLAY_NAMES.keys())}",
        )

    try:
        result = predict(
            text=request.message,
            model_name=request.model,
            save_to_db=request.save_to_db,
            top_n_highlights=request.top_n_highlights,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model not trained yet: {exc}")
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return PredictResponse(
        original_message=result.original_message,
        translated_message=result.translated_message,
        detected_language=result.detected_language,
        language_code=result.language_code,
        language_flag=result.language_flag,
        was_translated=result.was_translated,
        cleaned_message=result.cleaned_message,
        label=result.label,
        confidence=result.confidence,
        model_used=result.model_used,
        token_highlights=result.token_highlights,
        inference_time_ms=result.inference_time_ms,
    )


# ──────────────────────────────────────────────────────────────────────────────
# GET /models
# ──────────────────────────────────────────────────────────────────────────────

_MODEL_META: Dict[str, Dict[str, str]] = {
    "Naive Bayes": {
        "description": "Multinomial Naive Bayes with TF-IDF features. Fast and interpretable baseline.",
        "type": "Classical ML",
    },
    "Logistic Regression": {
        "description": "Logistic Regression with TF-IDF features. Good balance of speed and accuracy.",
        "type": "Classical ML",
    },
    "SVM": {
        "description": "Linear SVC with Platt scaling for probability estimates. Excellent for text.",
        "type": "Classical ML",
    },
    "LSTM": {
        "description": "Bidirectional LSTM with learned word embeddings. Captures sequential context.",
        "type": "Deep Learning",
    },
    "DistilBERT": {
        "description": "DistilBERT fine-tuned on spam dataset. 40% smaller, 60% faster than BERT.",
        "type": "Transformer",
    },
    "Multilingual BERT": {
        "description": "bert-base-multilingual-cased. Supports 100+ languages for spam detection.",
        "type": "Transformer",
    },
}


@app.get(
    "/models",
    response_model=List[ModelInfo],
    summary="List available models",
    tags=["Models"],
)
async def list_models():
    """Return all 6 models with availability status and metadata."""
    available = set(get_available_models())
    return [
        ModelInfo(
            name=name,
            description=meta["description"],
            available=name in available,
            type=meta["type"],
        )
        for name, meta in _MODEL_META.items()
    ]


# ──────────────────────────────────────────────────────────────────────────────
# GET /health
# ──────────────────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health_check():
    """Return service health and list of loaded model names."""
    return HealthResponse(
        status="ok",
        models_loaded=get_available_models(),
        timestamp=datetime.utcnow().isoformat(),
    )


# ──────────────────────────────────────────────────────────────────────────────
# GET /history
# ──────────────────────────────────────────────────────────────────────────────

@app.get(
    "/history",
    summary="Get prediction history",
    tags=["History"],
)
async def get_history(
    label: Optional[str] = Query(None, description="Filter: 'spam' or 'ham'"),
    start_date: Optional[str] = Query(None, description="ISO datetime start (e.g. 2024-01-01T00:00:00)"),
    end_date: Optional[str] = Query(None, description="ISO datetime end"),
    limit: int = Query(500, ge=1, le=5000, description="Max rows to return"),
):
    """
    Retrieve prediction history with optional filters.

    - Filter by label (spam/ham)
    - Filter by date range
    - Limit result count
    """
    try:
        if label:
            rows = get_predictions_by_label(label)
        elif start_date and end_date:
            start_dt = datetime.fromisoformat(start_date)
            end_dt = datetime.fromisoformat(end_date)
            rows = get_predictions_by_date(start_dt, end_dt)
        else:
            rows = get_all_predictions()

        return {"count": len(rows[:limit]), "predictions": rows[:limit]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ──────────────────────────────────────────────────────────────────────────────
# GET /stats
# ──────────────────────────────────────────────────────────────────────────────

@app.get(
    "/stats",
    response_model=StatsResponse,
    summary="Aggregated statistics",
    tags=["Analytics"],
)
async def get_stats():
    """Return aggregated prediction statistics."""
    all_preds = get_all_predictions()
    total = len(all_preds)
    spam_count = sum(1 for p in all_preds if p["label"] == "spam")
    ham_count = total - spam_count
    spam_pct = round((spam_count / total * 100) if total > 0 else 0, 2)

    return StatsResponse(
        total_predictions=total,
        spam_count=spam_count,
        ham_count=ham_count,
        spam_percentage=spam_pct,
        model_usage=get_model_usage_stats(),
        language_distribution=get_language_stats(),
    )


# ──────────────────────────────────────────────────────────────────────────────
# GET /export
# ──────────────────────────────────────────────────────────────────────────────

@app.get(
    "/export",
    summary="Export predictions as CSV",
    tags=["History"],
)
async def export_predictions():
    """Download all prediction history as a CSV file."""
    csv_content = export_to_csv()
    if not csv_content:
        raise HTTPException(status_code=404, detail="No prediction history found.")

    return StreamingResponse(
        io.StringIO(csv_content),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=spam_predictions.csv"},
    )


# ──────────────────────────────────────────────────────────────────────────────
# DELETE /history
# ──────────────────────────────────────────────────────────────────────────────

@app.delete(
    "/history",
    summary="Clear prediction history",
    tags=["History"],
)
async def delete_history():
    """Delete all rows from the predictions table."""
    count = clear_history()
    return {"message": f"Cleared {count} prediction(s) from history."}


# ──────────────────────────────────────────────────────────────────────────────
# Root redirect
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return JSONResponse({"message": "Spam Classifier API — visit /docs for interactive documentation."})
