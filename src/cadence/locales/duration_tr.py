"""Exact, speakable answers to standalone Turkish duration conversions."""

from __future__ import annotations

import re

from .tr import turkish_lower

_SECONDS = {"hafta": 604800, "gün": 86400, "saat": 3600, "dakika": 60, "saniye": 1}
_UNITS = "|".join(_SECONDS)
_ONES = ("", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
_TENS = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
# Dictation often omits the punctuation between a topic switch and the new question.
_DISMISSAL = re.compile(
    r"^(?:(?:hayır|yok)[, ]+)?(?:(?:masalı|hik[aâ]yeyi|onu|bunu|o konuyu) )?"
    r"(?:bırak|boş ?ver|geç|vazgeçtim)[.!?, ]+"
)
_QUESTION = re.compile(
    rf"(?:dot[, ]+)?([0-9]{{1,3}}|[a-zçğıöşü]+) ({_UNITS})(?:da|de|te|ta)? kaç ({_UNITS})"
    r"(?:(?:dir|dır|dür|tir)| (?:var|eder))?[?.!]*"
)


def _group(value: int) -> str:
    hundreds, rest = divmod(value, 100)
    tens, ones = divmod(rest, 10)
    words = (
        _ONES[hundreds] if hundreds > 1 else "",
        "yüz" if hundreds else "",
        _TENS[tens],
        _ONES[ones],
    )
    return " ".join(word for word in words if word)


def _spoken(value: int) -> str:
    millions, rest = divmod(value, 1_000_000)
    thousands, units = divmod(rest, 1000)
    words = (
        f"{_group(millions)} milyon" if millions else "",
        _group(thousands) if thousands > 1 else "",
        "bin" if thousands else "",
        _group(units),
    )
    return " ".join(word for word in words if word)


def duration_answer(text: str) -> str | None:
    """Only convert complete requests with an exact whole-unit result."""
    line = " ".join(turkish_lower(text).split())
    match = _QUESTION.fullmatch(_DISMISSAL.sub("", line))
    if match is None:
        return None
    amount, source, target = match.groups()
    if amount.isdecimal():
        count = int(amount)
    elif amount in _ONES:
        count = _ONES.index(amount)
    elif amount in _TENS:
        count = 10 * _TENS.index(amount)
    else:
        return None
    result, remainder = divmod(count * _SECONDS[source], _SECONDS[target])
    if not result or remainder:
        return None
    return f"{_spoken(result).capitalize()} {target}."
