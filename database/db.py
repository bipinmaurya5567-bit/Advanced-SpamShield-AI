"""
database/db.py
──────────────
SQLite + SQLAlchemy ORM layer for the Spam Message Classifier.

Tables
------
Predictions : stores every classification result with metadata.

Public API
----------
save_prediction(data)           → int  (row id)
get_all_predictions()           → list[dict]
get_predictions_by_label(label) → list[dict]
get_predictions_by_date(s, e)   → list[dict]
get_model_usage_stats()         → dict[str, int]
get_language_stats()            → dict[str, int]
export_to_csv()                 → str  (CSV text)
clear_history()                 → int  (rows deleted)
"""

from __future__ import annotations

import csv
import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# ──────────────────────────────────────────────────────────────────────────────
# Database setup
# ──────────────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "spam_classifier.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False}, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


# ──────────────────────────────────────────────────────────────────────────────
# ORM Model
# ──────────────────────────────────────────────────────────────────────────────

class Prediction(Base):
    """One row per classification request."""

    __tablename__ = "predictions"

    id: int = Column(Integer, primary_key=True, index=True, autoincrement=True)
    original_message: str = Column(Text, nullable=False)
    translated_message: Optional[str] = Column(Text, nullable=True)
    detected_language: str = Column(String(64), nullable=False, default="English")
    cleaned_message: str = Column(Text, nullable=False)
    label: str = Column(String(8), nullable=False)          # "spam" | "ham"
    confidence: float = Column(Float, nullable=False)
    model_used: str = Column(String(64), nullable=False)
    timestamp: datetime = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "original_message": self.original_message,
            "translated_message": self.translated_message,
            "detected_language": self.detected_language,
            "cleaned_message": self.cleaned_message,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "model_used": self.model_used,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Table creation
# ──────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


# ──────────────────────────────────────────────────────────────────────────────
# CRUD helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_prediction(data: Dict[str, Any]) -> int:
    """
    Persist a prediction result to the database.

    Parameters
    ----------
    data : dict with keys matching Prediction columns.

    Returns
    -------
    int : auto-assigned row id.
    """
    with SessionLocal() as session:
        row = Prediction(
            original_message=data.get("original_message", ""),
            translated_message=data.get("translated_message"),
            detected_language=data.get("detected_language", "English"),
            cleaned_message=data.get("cleaned_message", ""),
            label=data.get("label", "ham"),
            confidence=float(data.get("confidence", 0.0)),
            model_used=data.get("model_used", "unknown"),
            timestamp=data.get("timestamp", datetime.utcnow()),
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.id


def get_all_predictions() -> List[Dict[str, Any]]:
    """Return all prediction rows, newest first."""
    with SessionLocal() as session:
        rows = session.query(Prediction).order_by(Prediction.timestamp.desc()).all()
        return [r.to_dict() for r in rows]


def get_predictions_by_label(label: str) -> List[Dict[str, Any]]:
    """
    Filter predictions by label.

    Parameters
    ----------
    label : "spam" or "ham"
    """
    with SessionLocal() as session:
        rows = (
            session.query(Prediction)
            .filter(Prediction.label == label.lower())
            .order_by(Prediction.timestamp.desc())
            .all()
        )
        return [r.to_dict() for r in rows]


def get_predictions_by_date(
    start: datetime, end: datetime
) -> List[Dict[str, Any]]:
    """
    Filter predictions within a date range (inclusive).

    Parameters
    ----------
    start : datetime (UTC)
    end   : datetime (UTC)
    """
    with SessionLocal() as session:
        rows = (
            session.query(Prediction)
            .filter(Prediction.timestamp >= start, Prediction.timestamp <= end)
            .order_by(Prediction.timestamp.desc())
            .all()
        )
        return [r.to_dict() for r in rows]


def get_model_usage_stats() -> Dict[str, int]:
    """
    Return a dict mapping model_name → number of predictions made.
    """
    with SessionLocal() as session:
        results = (
            session.query(Prediction.model_used, func.count(Prediction.id))
            .group_by(Prediction.model_used)
            .all()
        )
        return {model: count for model, count in results}


def get_language_stats() -> Dict[str, int]:
    """
    Return a dict mapping detected_language → number of predictions.
    """
    with SessionLocal() as session:
        results = (
            session.query(Prediction.detected_language, func.count(Prediction.id))
            .group_by(Prediction.detected_language)
            .all()
        )
        return {lang: count for lang, count in results}


def export_to_csv() -> str:
    """
    Serialize all predictions as a CSV string.

    Returns
    -------
    str : CSV-formatted text (UTF-8).
    """
    rows = get_all_predictions()
    if not rows:
        return ""

    output = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def clear_history() -> int:
    """
    Delete all prediction rows.

    Returns
    -------
    int : number of rows deleted.
    """
    with SessionLocal() as session:
        count = session.query(Prediction).count()
        session.query(Prediction).delete()
        session.commit()
        return count


# ──────────────────────────────────────────────────────────────────────────────
# Initialise on import
# ──────────────────────────────────────────────────────────────────────────────

init_db()
