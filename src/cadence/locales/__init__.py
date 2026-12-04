"""Registry of built-in locales."""

from __future__ import annotations

from .base import Locale
from .en import ENGLISH
from .tr import TURKISH

_REGISTRY: dict[str, Locale] = {locale.code: locale for locale in (TURKISH, ENGLISH)}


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
