"""Registry of built-in locales."""

from __future__ import annotations

from . import voice_en, voice_tr
from .base import Locale
from .en import ENGLISH
from .live import NO_LISTENING_RULES, Listening
from .tr import TURKISH

_REGISTRY: dict[str, Locale] = {locale.code: locale for locale in (TURKISH, ENGLISH)}


def listening_for(locale: Locale) -> Listening:
    """Listening cues for the built-in languages, shared with the voice bridge."""
    return {"tr": voice_tr.LISTENING, "en": voice_en.LISTENING}.get(locale.code, NO_LISTENING_RULES)


def get_locale(code: str) -> Locale:
    """Look a locale up by language code (``"tr"``, ``"en"``, also ``"tr-TR"``)."""
    key = code.strip().lower().split("-")[0].split("_")[0]
    try:
        return _REGISTRY[key]
    except KeyError:
        raise ValueError(
            f"unsupported language {code!r}; available: {available_locales()}"
        ) from None


def register_locale(locale: Locale) -> None:
    """Make a custom locale available to ``get_locale`` (for plug-ins and tests)."""
    _REGISTRY[locale.code] = locale


def available_locales() -> list[str]:
    return sorted(_REGISTRY)


__all__ = ["ENGLISH", "TURKISH", "Locale", "available_locales", "get_locale", "register_locale"]
