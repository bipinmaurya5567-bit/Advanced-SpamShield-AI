"""
src/translator.py
─────────────────
Language detection + translation pipeline.

Public API
----------
detect_and_translate(text: str) → TranslationResult
    Auto-detects the input language and translates to English when needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────────
# Optional imports — degrade gracefully if packages are missing
# ──────────────────────────────────────────────────────────────────────────────

try:
    from langdetect import detect, LangDetectException  # type: ignore
    _LANGDETECT_OK = True
except ImportError:
    _LANGDETECT_OK = False
    logging.warning("langdetect not installed — language detection disabled.")

try:
    from deep_translator import GoogleTranslator  # type: ignore
    _TRANSLATOR_OK = True
except ImportError:
    _TRANSLATOR_OK = False
    logging.warning("deep-translator not installed — translation disabled.")

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Language metadata
# ──────────────────────────────────────────────────────────────────────────────

#: Map ISO 639-1 code → (human-readable name, flag emoji)
LANGUAGE_MAP: dict[str, tuple[str, str]] = {
    "en": ("English", "🇬🇧"),
    "hi": ("Hindi", "🇮🇳"),
    "es": ("Spanish", "🇪🇸"),
    "fr": ("French", "🇫🇷"),
    "de": ("German", "🇩🇪"),
    "ar": ("Arabic", "🇸🇦"),
    "pt": ("Portuguese", "🇵🇹"),
    "it": ("Italian", "🇮🇹"),
    "ru": ("Russian", "🇷🇺"),
    "zh-cn": ("Chinese", "🇨🇳"),
    "zh-tw": ("Chinese (Traditional)", "🇹🇼"),
    "ja": ("Japanese", "🇯🇵"),
    "ko": ("Korean", "🇰🇷"),
    "nl": ("Dutch", "🇳🇱"),
    "pl": ("Polish", "🇵🇱"),
    "tr": ("Turkish", "🇹🇷"),
    "vi": ("Vietnamese", "🇻🇳"),
    "th": ("Thai", "🇹🇭"),
    "sv": ("Swedish", "🇸🇪"),
    "da": ("Danish", "🇩🇰"),
    "fi": ("Finnish", "🇫🇮"),
    "no": ("Norwegian", "🇳🇴"),
    "cs": ("Czech", "🇨🇿"),
    "hu": ("Hungarian", "🇭🇺"),
    "ro": ("Romanian", "🇷🇴"),
    "uk": ("Ukrainian", "🇺🇦"),
    "el": ("Greek", "🇬🇷"),
    "bg": ("Bulgarian", "🇧🇬"),
    "hr": ("Croatian", "🇭🇷"),
    "sk": ("Slovak", "🇸🇰"),
    "sl": ("Slovenian", "🇸🇮"),
    "sr": ("Serbian", "🇷🇸"),
    "ca": ("Catalan", "🏴"),
    "he": ("Hebrew", "🇮🇱"),
    "id": ("Indonesian", "🇮🇩"),
    "ms": ("Malay", "🇲🇾"),
    "fa": ("Persian", "🇮🇷"),
    "bn": ("Bengali", "🇧🇩"),
    "ur": ("Urdu", "🇵🇰"),
    "ta": ("Tamil", "🇮🇳"),
    "te": ("Telugu", "🇮🇳"),
    "ml": ("Malayalam", "🇮🇳"),
}

#: Sample non-English spam messages for quick testing
SAMPLE_SPAM: dict[str, str] = {
    "Hindi": "बधाई हो! आपने ₹50,000 जीते हैं। अभी क्लिक करें और अपना इनाम प्राप्त करें!",
    "Spanish": "¡Felicitaciones! Has ganado un premio de €10,000. Haz clic ahora para reclamar tu dinero.",
    "French": "Félicitations ! Vous avez gagné un iPhone gratuit. Cliquez ici pour réclamer votre prix maintenant !",
    "German": "Herzlichen Glückwunsch! Sie haben €5.000 gewonnen. Klicken Sie hier, um Ihre Belohnung zu erhalten!",
    "Arabic": "تهانينا! لقد ربحت 10000 دولار. انقر هنا الآن للمطالبة بجائزتك!",
    "Chinese": "恭喜您！您赢得了¥10,000奖励。立即点击领取您的奖品！",
    "Japanese": "おめでとうございます！¥100,000を獲得しました。今すぐクリックして賞品を受け取ってください！",
    "Korean": "축하합니다! ₩1,000,000을 획득했습니다. 지금 클릭하여 상품을 받으세요!",
}


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TranslationResult:
    """Holds the output of :func:`detect_and_translate`."""

    original: str
    translated: str
    language: str          # Human-readable, e.g. "Hindi"
    language_code: str     # ISO code, e.g. "hi"
    language_flag: str     # Emoji, e.g. "🇮🇳"
    was_translated: bool

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "translated": self.translated,
            "language": self.language,
            "language_code": self.language_code,
            "language_flag": self.language_flag,
            "was_translated": self.was_translated,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Core function
# ──────────────────────────────────────────────────────────────────────────────

def detect_and_translate(text: str) -> TranslationResult:
    """
    Auto-detect the language of *text* and translate to English if needed.

    Parameters
    ----------
    text : str
        Raw input message (any language).

    Returns
    -------
    TranslationResult
        Dataclass with original, translated text, language info, and a flag
        indicating whether translation was performed.

    Notes
    -----
    * If ``langdetect`` is unavailable, language is assumed to be English.
    * If ``deep-translator`` is unavailable or translation fails, the original
      text is returned unchanged.
    * Short inputs (<3 chars) skip detection and are treated as English.
    """
    if not text or not text.strip():
        return TranslationResult(
            original=text,
            translated=text,
            language="English",
            language_code="en",
            language_flag="🇬🇧",
            was_translated=False,
        )

    # ── Step 1: detect language ──────────────────────────────────────────────
    lang_code = "en"
    if _LANGDETECT_OK and len(text.strip()) >= 3:
        try:
            lang_code = detect(text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Language detection failed: %s — assuming English.", exc)
            lang_code = "en"

    # Normalise Chinese variants
    if lang_code.startswith("zh"):
        lang_code = "zh-cn"

    lang_name, lang_flag = LANGUAGE_MAP.get(lang_code, ("Unknown", "🌐"))

    # ── Step 2: translate if not English ─────────────────────────────────────
    translated_text = text
    was_translated = False

    if lang_code not in ("en",) and _TRANSLATOR_OK:
        try:
            translator = GoogleTranslator(source="auto", target="en")
            translated_text = translator.translate(text)
            was_translated = True
            logger.info(
                "Translated from %s (%s) → English. Preview: %.60s…",
                lang_name,
                lang_code,
                translated_text,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Translation failed: %s — using original text.", exc)
            translated_text = text

    return TranslationResult(
        original=text,
        translated=translated_text,
        language=lang_name,
        language_code=lang_code,
        language_flag=lang_flag,
        was_translated=was_translated,
    )


def get_sample_spam() -> dict[str, str]:
    """Return the built-in multilingual spam examples."""
    return SAMPLE_SPAM


def get_supported_languages() -> list[dict]:
    """Return metadata for all supported languages."""
    return [
        {"code": code, "name": name, "flag": flag}
        for code, (name, flag) in LANGUAGE_MAP.items()
    ]
