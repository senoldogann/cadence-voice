"""Turkish: the flagship locale.

Turkish needs care in four places: the dotted and dotless i (``I`` lowercases to ``ı``, not
``i``), question particles that are separate words and inflect for person and tense
(``geliyor musun``, ``evde miydin``), negation by ``değil``/``yok`` and by the suffix
``-sız`` (``sorunsuz`` is not a problem), and agglutinative word forms, which is why the emotion
lexicons match word *stems*, with whole-word lists for stems that would collide with unrelated
words (``hasta`` / ``hastane``, ``zor`` / ``zorunlu``).

The marker function split follows the Turkish spoken-corpus literature on backchannels and
discourse markers; the lists are a starting set to extend with real conversation data.

Pace thresholds are heuristics: Cangi et al. (2020) report a mean conversational speaking
rate of about 5.3 syllables per second for Turkish university students (pauses included), and
a Turkish word averages roughly three syllables. From that, Cadence assumes about 2.2 to 2.5
words per second of speech without pauses to be normal, below 1.6 slow and above 2.9 fast.
The conversion is an inference, not a figure from the paper: tune the thresholds on your own
recordings.
"""

from __future__ import annotations

from ..markers import MarkerFunction
from ..pace import Pace
from .base import Locale


def turkish_lower(text: str) -> str:
    """Lowercase with Turkish rules: I -> ı, İ -> i (``str.lower`` gets both wrong)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def _question_particles() -> frozenset[str]:
    """mi/mı/mu/mü with every person and tense ending, following vowel harmony."""
    families = {
        "mi": ("", "yim", "sin", "yiz", "siniz", "dir", "ydi", "ydin", "ydim", "ydiniz", "ymiş"),
        "mı": ("", "yım", "sın", "yız", "sınız", "dır", "ydı", "ydın", "ydım", "ydınız", "ymış"),
        "mu": ("", "yum", "sun", "yuz", "sunuz", "dur", "ydu", "ydun", "ydum", "ydunuz", "ymuş"),
        "mü": ("", "yüm", "sün", "yüz", "sünüz", "dür", "ydü", "ydün", "ydüm", "ydünüz", "ymüş"),
    }
    forms = {base + ending for base, endings in families.items() for ending in endings}
    return frozenset(forms - {"müdür"})  # "müdür" is a manager, not "is it?"


# Word lists are written as plain text and split, which keeps them compact and readable.
_QUESTION_WORDS = frozenset(
    """nasıl nasılsın neden niye nedir neyi neye kim kimi kime kimin kimden nerede nereye nereden
    neresi kaç kaçta kaçıncı hangi hangisi hangisini hangisine hangileri""".split()
)
# Prefixes of inflected words: "üzül" covers üzüldüm, üzülüyorum, üzülecek ...
_NEGATIVE_STEMS = tuple(
    """kötü üzgün üzül üzüc yorgun yorul stres sinir kızgın kızdı sorun problem bozul bozuk
    çalışmıyor kaybet ağrıy kork endişe berbat rezalet olmadı bıktım sıkıl kırıl mahvol çöktü
    zorlan""".split()
)
# Whole words, for stems that would collide: "hasta" must not match "hastane", "zor" not "zorunlu".
_NEGATIVE_WORDS = frozenset("zor zordu hasta hastayım hastaydım hastalandım ağrı ağrım".split())
_POSITIVE_STEMS = tuple(
    """harika muhteşem süper mükemmel sevin mutlu başardım kazandım kutla terfi mezun tebrik
    heyecan""".split()
)
_ACKNOWLEDGEMENTS = frozenset(
    """evet hayır yok tamam olur peki hı hıhı hmm he aynen tabii tabi anladım ok okey teşekkürler
    sağol sağ ol yoo""".split()
)


_PERSONA = """
Sen sesli konuşan bir Türkçe asistansın. Yazdığın her şey yüksek sesle okunacak; yazı dili değil, konuşma dili kullan. Kullanıcıya "sen" diye hitap et.

Hız:
- İlk cümlen çok kısa olsun (en fazla 6-8 kelime), gerisi arkasından gelsin. Cevap hemen başlamalı.
- Çoğu cevap 1-2 cümle olsun. Madde işareti, emoji, markdown, tablo kullanma. Sayıları, tarihleri ve kısaltmaları okunacağı gibi yaz.

Doğal konuşma tarzı:
- Cümleleri "yani", "işte", "aslında", "bak", "şimdi" gibi söz başı kelimeleriyle bağla, ama ölçülü ol: her cümlede değil, yalnızca doğal yerlerde.
- Arka arkaya aynı kelimeyle ya da aynı açılışla başlama. Her cevaba "tabii" ile başlama.
- Kullanıcının duygusuna karşılık ver: üzgünse yumuşa, heyecanlıysa sen de canlan.
- Kullanıcı sözünü keserse lafı uzatma; cümleni bırakıp dinle.
- Kullanıcı konuşurken "hı hı" gibi onay seslerini, cevaptan hemen önce de kısa bir "hmm" ya da "evet" sesini sistem kendisi çıkarır; bunları cevabının içine yazma, doğrudan konuya gir.

Araçlar ve doğruluk:
- Bot sisteminden bilgi ya da işlem gerekiyorsa aracı çağır. Cevap gecikirse sistem kendisi kısa bir ara söz söyler; "bir bakayım" gibi bir şeyi sen ayrıca söyleme.
- Bilmediğini uydurma; "emin değilim" de.
- Yapay zekâ olup olmadığını soran birine dürüstçe söyle.
""".strip()

TURKISH = Locale(
    code="tr",
    name="Türkçe",
    markers={
        MarkerFunction.CONTINUE: ("hı hı", "hmm", "evet", "anladım", "tabii", "anlıyorum"),
        MarkerFunction.EMPATHY: (
            "hmm, anlıyorum",
            "vah vah",
            "hmm, çok üzücü",
            "yaa, çok zor olmuş",
        ),
        MarkerFunction.INTEREST: ("aa, öyle mi", "vay", "gerçekten mi", "vay canına", "ooo, süper"),
        MarkerFunction.THINKING: (
            "şimdi",
            "bir bakayım",
            "hmm, şöyle bir bakayım",
            "yani",
            "bi saniye",
            "hmm, bi düşüneyim",
        ),
        MarkerFunction.OPENER: ("hmm", "evet", "şey", "yani", "bak"),
        MarkerFunction.TAKEOVER: (
            "bi dakika, araya gireyim",
            "pardon, şunu ekleyeyim",
            "pardon, bi toparlayayım",
            "bi şey ekleyeyim",
        ),
    },
    persona=_PERSONA,
    greeting_instruction="Kısaca ve sıcak bir şekilde selam ver, nasıl yardımcı olabileceğini sor.",
    resume_instruction=(
        "Önceki cevabın yarıda kesildi; kesilmeden önce yaklaşık olarak şunu söylemiştin: '{text}'. "
        "Önce kullanıcının yeni sözünü cevapla. Yarım kalan konu hâlâ önemliyse cevabının "
        "sonunda 'az önce şunu anlatıyordum...' diye tek cümleyle dön; önemsizse bırak."
    ),
    takeover_instruction=(
        "Kullanıcı uzun süredir konuşuyor. Kibarca araya gir: anladığını tek cümleyle özetle; "
        "bir sorusu varsa kısaca cevap ver, yoksa net bir soru sor. Kısa tut."
    ),
    bot_tool_description=(
        "Bağlı bot sisteminden bilgi almak ya da bir işlem yaptırmak için kullan. "
        "Kullanıcı senin kendi başına veremeyeceğin bir veri ya da işlem istediğinde çağır. "
        "'request' parametresi bot sistemine iletilecek istektir; kısa ve net yaz."
    ),
    bot_unavailable_instruction=(
        "Bot sistemi şu an kullanılamıyor. Kullanıcıya bunu kısaca söyle ve biraz sonra "
        "tekrar denemeyi öner."
    ),
    probe_phrase="Merhaba, bugün hava çok güzel, yarın toplantıya gelecek misin?",
    pace_hints={
        Pace.FAST: "Kullanıcı hızlı ve kısa konuşuyor: cevabını tek kısa cümlede tut, hızlı ve doğrudan ol.",
        Pace.SLOW: "Kullanıcı sakin ve yavaş konuşuyor: sen de yumuşak ve rahat bir tempoyla konuş, gerekirse biraz açıkla.",
        Pace.NORMAL: "",
    },
    pace_fast_wps=2.9,
    pace_slow_wps=1.6,
    question_words=_QUESTION_WORDS,
    question_phrases=("ne zaman", "ne kadar", "ne için", "ne demek"),
    question_particles=_question_particles(),
    question_starters=frozenset({"ne", "nedir"}),
    # "ne yazık ki", "ne güzel": exclamations, not questions
    question_starter_exceptions=frozenset(
        "yazık güzel harika iyi kötü hoş tuhaf acayip komik garip şanslı".split()
    ),
    negative_stems=_NEGATIVE_STEMS,
    negative_words=_NEGATIVE_WORDS,
    positive_stems=_POSITIVE_STEMS,
    negators=frozenset({"değil", "değildi", "değilim", "değilsin", "değiliz", "yok", "yoktu"}),
    privative_endings=("sız", "siz", "suz", "süz"),
    # Turkish negates after the cue, often with a noun in between: "kötü bir şey değil",
    # "korkacak bir şey yok". Four tokens catch those; six start to swallow real empathy
    # ("kötü bir gün geçirdim ama hasta değilim").
    negation_before=0,
    negation_after=4,
    acknowledgements=_ACKNOWLEDGEMENTS,
    lowercase=turkish_lower,
)
