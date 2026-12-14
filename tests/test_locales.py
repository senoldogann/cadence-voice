import dataclasses

import pytest

from cadence import locales
from cadence.coordinator import TurnCoordinator
from cadence.events import UserSpeechEnded, UserSpeechStarted, UserTurnCommitted
from cadence.locales import (
    ENGLISH,
    TURKISH,
    available_locales,
    get_locale,
    register_locale,
    voice_en,
    voice_tr,
)
from cadence.locales.tr import turkish_lower
from cadence.markers import MarkerFunction
from cadence.pace import Pace
from cadence.settings import Settings


def test_turkish_lowercase_handles_dotted_and_dotless_i():
    assert turkish_lower("ISPARTA") == "ısparta"
    assert turkish_lower("İSTANBUL") == "istanbul"
    assert turkish_lower("Işık İçin") == "ışık için"


@pytest.mark.parametrize(
    "text",
    [
        "bu akşam hava nasıl olacak",
        "yarın bize gelir misin",
        "sen de gelecek misin",
        "bu doğru mu",
        "kaç saat sürer",
        "ne zaman başlıyoruz",
        "bunu anladın mı",
        "tamam mı?",
        "gelmiyor musun",
        "dün evde miydin",
        "ne yapıyorsun",
        "kaçta geliyorsun",
        "hangisini seçmem gerek",
        "orada mıydınız",
    ],
)
def test_turkish_questions_are_recognised(text):
    assert TURKISH.is_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "dün akşam arkadaşımla buluştum",
        "bence bu iyi bir fikir",
        "mutlu muyum bilmiyorum ama devam edeceğiz",
        "bu nedenle toplantıyı erteledik",
        "",
    ],
)
def test_turkish_statements_are_not_questions(text):
    assert not TURKISH.is_question(text)


@pytest.mark.parametrize(
    "text",
    ["ne yazık ki işten çıkarıldım", "ne güzel bir gün", "geçen yıl okulu yeni müdür yönetti"],
)
def test_turkish_exclamations_and_a_manager_are_not_questions(text):
    assert not TURKISH.is_question(text)


def test_ne_still_opens_a_question_when_it_is_not_an_exclamation():
    assert TURKISH.is_question("ne yapıyorsun bütün gün")
    assert TURKISH.is_question("ne")


def test_every_generated_question_particle_form_is_lowercase_turkish():
    particles = TURKISH.question_particles
    assert {"mi", "mı", "mu", "mü", "miydin", "mıydınız", "muydum", "müydü", "misiniz"} <= particles
    assert all(p == turkish_lower(p) for p in particles)


@pytest.mark.parametrize(
    "text",
    ["do you think it will rain", "how should I tell her", "is this the right way", "really?"],
)
def test_english_questions_are_recognised(text):
    assert ENGLISH.is_question(text)


def test_english_statement_is_not_a_question():
    assert not ENGLISH.is_question("so yesterday I went out with a friend")


def test_acknowledgements_must_consist_only_of_acknowledgement_words():
    assert TURKISH.is_acknowledgement("evet tamam")
    assert TURKISH.is_acknowledgement("Sağ ol")
    assert not TURKISH.is_acknowledgement("evet ama yarın olmaz")
    assert not TURKISH.is_acknowledgement("")
    assert ENGLISH.is_acknowledgement("yeah okay")
    assert not ENGLISH.is_acknowledgement("okay but not tomorrow")


def test_emotion_cues_match_word_stems_in_agglutinative_forms():
    assert TURKISH.has_negative_cue("çok üzüldüm buna")
    assert TURKISH.has_negative_cue("Arabam bozuldu")
    assert TURKISH.has_negative_cue("bu iş çok zordu")
    assert TURKISH.has_positive_cue("terfi aldım")
    assert not TURKISH.has_negative_cue("dün çarşıya gittim")
    assert ENGLISH.has_negative_cue("it was a terrible day")
    assert ENGLISH.has_positive_cue("we won the game")


@pytest.mark.parametrize(
    "text",
    [
        "sorun yok halloldu",
        "kötü değil aslında",
        "sorunsuz geçti",
        "korkusuz biri",
        "bu hiç zor değil",
    ],
)
def test_negated_turkish_cues_are_not_bad_news(text):
    assert not TURKISH.has_negative_cue(text)


@pytest.mark.parametrize(
    "text",
    ["hastanede çalışıyorum", "zorundayım gitmeye", "Ağrı'ya gittik", "zorunlu bir toplantı"],
)
def test_turkish_words_that_merely_start_like_a_cue_are_not_cues(text):
    assert not TURKISH.has_negative_cue(text)


@pytest.mark.parametrize(
    "text",
    ["no problem at all", "it wasn't bad at all", "I'm not tired anymore", "it isn’t sad really"],
)
def test_negated_english_cues_are_not_bad_news(text):
    assert not ENGLISH.has_negative_cue(text)


@pytest.mark.parametrize(
    "text",
    ["I won't go", "I wonder why", "new hardware arrived", "the badge is ready", "a broker called"],
)
def test_english_look_alike_words_are_not_cues(text):
    assert not ENGLISH.has_negative_cue(text)
    assert not ENGLISH.has_positive_cue(text)


def test_a_negation_far_from_the_cue_does_not_cancel_it():
    assert ENGLISH.has_negative_cue("I do not know why but today was a terrible one")


@pytest.mark.parametrize(
    "text",
    ["bu kötü bir şey değil bence", "korkacak bir şey yok dedi doktor", "süper bir gün değildi"],
)
def test_turkish_negation_may_follow_the_cue_across_a_noun(text):
    assert not TURKISH.has_negative_cue(text)
    assert not TURKISH.has_positive_cue(text)


def test_a_distant_turkish_negation_does_not_swallow_real_bad_news():
    assert TURKISH.has_negative_cue("kötü bir gün geçirdim ama hasta değilim")


def test_a_negation_never_reaches_across_a_comma():
    assert ENGLISH.has_negative_cue("I'm not happy, I'm upset about the whole thing")
    assert not ENGLISH.has_negative_cue("I'm not upset, honestly")


def test_turkish_negation_follows_the_cue_it_does_not_precede_it():
    assert TURKISH.has_negative_cue("yok yok işler çok kötü gidiyor")
    assert not TURKISH.has_negative_cue("işler kötü değil")
    assert TURKISH.has_negative_cue("yok, işler çok kötü")


def test_exclamation_mark_counts_as_positive_energy():
    assert ENGLISH.has_positive_cue("that was close!")


def test_registry_resolves_region_variants_and_rejects_unknown_languages():
    assert get_locale("tr-TR") is TURKISH
    assert get_locale("EN_us") is ENGLISH
    with pytest.raises(ValueError, match="available"):
        get_locale("xx")
    assert {"en", "tr"} <= set(available_locales())


@pytest.mark.parametrize("locale", [TURKISH, ENGLISH], ids=lambda loc: loc.code)
def test_built_in_locales_are_complete(locale):
    for function in MarkerFunction:
        assert len(locale.markers[function]) >= 4, function  # enough for the picker to vary
    assert set(locale.pace_hints) == set(Pace)
    assert locale.persona.strip()
    assert locale.bot_tool_description.strip()
    assert locale.bot_unavailable_instruction.strip()
    assert "{text}" in locale.resume_instruction
    assert locale.pace_slow_wps < locale.pace_fast_wps


@pytest.mark.parametrize("locale", [TURKISH, ENGLISH], ids=lambda loc: loc.code)
def test_no_two_phrases_of_a_function_are_the_same_sound(locale):
    for function, phrases in locale.markers.items():
        normalized = [p.replace(" ", "").replace("-", "") for p in phrases]
        assert len(set(normalized)) == len(normalized), function


def test_incomplete_locale_is_rejected_at_construction():
    broken_markers = {f: ("x",) for f in MarkerFunction if f is not MarkerFunction.THINKING}
    with pytest.raises(ValueError, match="lacks phrases"):
        dataclasses.replace(ENGLISH, markers=broken_markers)
    with pytest.raises(ValueError, match="resume_instruction"):
        dataclasses.replace(ENGLISH, resume_instruction="no slot")
    with pytest.raises(ValueError, match="bot_tool_description"):
        dataclasses.replace(ENGLISH, bot_tool_description=" ")
    with pytest.raises(ValueError, match="negation windows"):
        dataclasses.replace(ENGLISH, negation_before=-1)


def test_custom_locale_can_be_registered(monkeypatch):
    monkeypatch.setattr(locales, "_REGISTRY", dict(locales._REGISTRY))  # undone after the test
    german = dataclasses.replace(ENGLISH, code="de", name="Deutsch")
    register_locale(german)
    assert get_locale("de") is german
    assert "de" in available_locales()


@pytest.mark.parametrize(
    ("line", "other"),
    [
        ("Oğlum, ayakkabılarını giy, okula geç kalıyoruz.", True),
        ("Oğlum, dişlerini fırçala.", True),
        ("  KIZIM gel buraya", True),
        # said to an assistant too: the model decides, the server drops nothing
        ("Abi, yarın hava nasıl olacak?", False),
        ("Canım, bana bir fıkra anlat.", False),
        ("Abla bugün dolar ne kadar?", False),
        ("Canım, makarna ister misin?", False),
        ("Kızım, takvimime bakar mısın?", False),  # a question
        ("Oğlum ne yaptın", False),  # a question word, no "?" in the transcript
        ("Canım sıkılıyor bugün.", False),  # a word of endearment that is not a call
        ("Oğlum Dot'a sor bakalım.", False),  # names the assistant
        ("Bana yarın için bir liste önerir misin?", False),
        ("Annemi aradım dün.", False),  # "anne" only as a whole word
        ("", False),
    ],
)
def test_a_line_calling_someone_else_is_told_apart(line: str, other: bool) -> None:
    from cadence.locales import voice_en, voice_tr

    assert voice_tr.LISTENING.calls_someone_else(line) is other
    assert voice_en.LISTENING.calls_someone_else(line) is False  # no rule in that copy


def test_a_single_waiting_line_is_refused() -> None:
    from cadence.locales import voice_tr

    with pytest.raises(ValueError, match="work_waiting"):
        dataclasses.replace(voice_tr.COPY, work_waiting=("tek",))


@pytest.mark.parametrize(
    ("text", "quiet"),
    [
        ("Alo, sesin gelmiyor.", True),
        ("Sana söylemedim.", True),
        ("Dur, bunu bir de İngilizce anlat.", False),
        ("Oğlum, montunu giy dedim ama beni duymadı.", False),
        ("Suyu bana uzatır mısın İngilizce nasıl denir?", False),
        ("Kızım, çantanı aldın mı?", True),
        ("Zeynep, suyu bana uzatır mısın? Dot, saat kaç?", False),
    ],
)
def test_turkish_listening_distinguishes_asides_from_reported_speech(
    text: str, quiet: bool
) -> None:
    from cadence.locales.voice_tr import LISTENING

    assert LISTENING.stay_silent(text) is quiet


@pytest.mark.parametrize(
    ("line", "pause", "resume", "silence", "continuer"),
    [
        ("Hold on a second.", True, False, True, False),
        ("Wait.", True, False, True, False),
        ("Okay, go on.", False, True, False, False),
        ("Stop talking, please.", False, False, True, False),
        ("Uh-huh.", False, False, False, True),
        ("Yeah, right.", False, False, False, True),
        ("Stop, I meant Tuesday.", False, False, False, False),
        ("How do you say wait in French?", False, False, False, False),
    ],
)
def test_english_listening_hears_stop_wait_go_on_and_continuers(
    line: str, pause: bool, resume: bool, silence: bool, continuer: bool
) -> None:
    rules = voice_en.LISTENING
    assert rules.requests_pause(line) is pause
    assert rules.requests_resume(line) is resume
    assert rules.requests_silence(line) is silence
    assert rules.is_continuer(line) is continuer


def test_the_page_gets_only_the_rules_it_weighs() -> None:
    message = voice_tr.LISTENING.as_message()
    assert set(message) == {"locale", "names", "calls_other", "question_words", "question_suffix"}


def test_a_host_named_assistant_reaches_the_core() -> None:
    rules = dataclasses.replace(voice_en.LISTENING, names=("aria",))
    coordinator = TurnCoordinator(Settings(), ENGLISH, listening=rules)
    coordinator.handle(UserSpeechStarted(t=0.0))
    coordinator.handle(UserSpeechEnded(t=1.0))
    assert coordinator.handle(UserTurnCommitted(t=1.1, text="Aria, stop.")) == []
    assert coordinator.trace[-1].reason == "quiet_requested"
