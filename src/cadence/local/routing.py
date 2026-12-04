"""Which requests are for Dot (real work) and which are for the fast local model (talk).

A 4B model asked to decide this itself got it wrong in 4 of 16 test requests, and the wrong
answers were the dangerous kind: it claimed to have looked at a calendar it cannot see. So the
decision is a plain, testable rule that costs no time, and it leans towards Dot: sending a chat
sentence to Dot costs a few seconds, answering a task from a model with no tools costs the truth.
"""

from __future__ import annotations

import re

from ..locales import TURKISH
from ..locales.base import Locale

# Things only the computer, the accounts or the web can answer or do.
_THINGS = (
    r"takvim|e-?posta|e-?mail|\bmail|mesaj|whatsapp|dosya|klasör|masaüstü|belge|doküman|\bpdf\b|"
    r"github|\brepo|\bdepo|\bkod\b|terminal|komut|uygulama|spotify|tarayıcı|internet|web\b|google|"
    r"haber|hava (durumu|kaç|nasıl)|alarm|randevu|hatırlat|hatırlatıcı|ekran görüntü|not defteri|"
    r"\bnot al|gönderi|abonelik|fatura|hesap"
)
# Verbs of doing, as stems.
_DOING = (
    r"\bbak(ar|abilir|sana|ıver|ar mısın)?\b|\baç\w*|\bkapat\w*|\byaz\w*|\bgönder\w*|"
    r"\bekle\w*|\bsil\w*|"
    r"\bara(r|yabilir|ma)\b|\baraştır\w*|\bbul\w*|\boku\w*|\bözetle\w*|\blistele\w*|\bkur\b|\bkurar\b|"
    r"\bçalıştır\w*|\bindir\w*|\boluştur\w*|\bdüzenle\w*|\bkaydet\w*|\bpaylaş\w*|\bplanla\w*|"
    r"\bayarla\w*|\bkontrol\w*|\bgetir\w*|\bgöster\w*|\bçal\b|\bçalar\b|\bbaşlat\w*|\bdurdur\w*|"
    r"\bçevir\w*|\bhesapla\w*|\bgüncelle\w*|\bcevapla\w*|\byanıtla\w*|\bhatırlat\w*|\bgit\b"
)
# Always for Dot, whatever else is said.
_ALWAYS = (
    r"hatırlat|özetle|araştır|internetten|internette|takvim|e-?posta|\bmail|github|"
    r"hava (durumu|kaç|nasıl)|kaç derece|ekran görüntü|dosya"
)

_THINGS_RE = re.compile(_THINGS)
_DOING_RE = re.compile(_DOING)
_ALWAYS_RE = re.compile(_ALWAYS)


def needs_dot(text: str, locale: Locale = TURKISH) -> bool:
    """True when the request is for Dot: a doing-verb together with a thing it acts on, or one
    of the words that can only mean real work."""
    lowered = locale.lowercase(text)
    if _ALWAYS_RE.search(lowered):
        return True
    return bool(_THINGS_RE.search(lowered) and _DOING_RE.search(lowered))
