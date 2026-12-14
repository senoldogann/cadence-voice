"""The local loop with fake ears, brain and mouth: timing, speculation, openers, interruption."""

import asyncio
import json
import logging
import time
from collections.abc import Callable

import numpy as np
import pytest

from cadence.events import ReplyLatencyMeasured
from cadence.local import conversation as conversation_module
from cadence.local import protocol
from cadence.local.clips import ClipBank, trim_marker
from cadence.local.conversation import Conversation, local_locale, marker_phrases
from cadence.local.engines import Transcript
from cadence.local.mlx_brain import MlxBrain
from cadence.local.vad import WINDOW_SAMPLES, SpeechDetector
from cadence.locales import TURKISH, voice_tr
from cadence.pace import Pace
from cadence.settings import Settings
from test_local_mlx_brain import FakeEngine

CHUNK = b"\x01\x00" * int(protocol.SPEAKER_RATE * 0.1)  # 100 ms of speech
SPEECH, QUIET = 0.9, 0.0
WINDOW = np.zeros(WINDOW_SAMPLES, dtype=np.int16).tobytes()


class FakeSTT:
    """Hears nothing; says ``volatile`` while fed, the next of ``finals`` per closed utterance."""

    def __init__(self, finals: list[str], volatile: str = "", delay: float = 0.02) -> None:
        self.finals, self.volatile, self.delay = list(finals), volatile, delay
        self.queue: asyncio.Queue[Transcript | None] = asyncio.Queue()
        self.fed = 0
        self.closed_utterances = 0

    async def start(self) -> None:
        pass

    async def feed(self, pcm: bytes) -> None:
        self.fed += 1
        if self.volatile and self.fed == 3:
            self.queue.put_nowait(Transcript("volatile", self.volatile, 0.0))

    async def end_utterance(self) -> None:
        self.closed_utterances += 1
        text = self.finals.pop(0) if self.finals else ""

        async def later() -> None:
            await asyncio.sleep(self.delay)
            self.queue.put_nowait(Transcript("final", text, 0.0))

        asyncio.get_running_loop().create_task(later())

    async def transcripts(self):
        while (item := await self.queue.get()) is not None:
            yield item

    async def aclose(self) -> None:
        self.queue.put_nowait(None)


class FakeBrain:
    def __init__(self, *pieces: str, delay: float = 0.0) -> None:
        self.pieces, self.delay = pieces, delay
        self.calls: list[tuple[str, list[str]]] = []

    async def reply(self, user_text: str, notes: list[str]):
        self.calls.append((user_text, list(notes)))
        for piece in self.pieces:
            await asyncio.sleep(self.delay)
            yield piece


class FakeMouth:
    def __init__(self, chunks: int = 1) -> None:
        self.chunks = chunks
        self.texts: list[str] = []

    async def synthesize(self, text: str):
        self.texts.append(text)
        for _ in range(self.chunks):
            yield CHUNK


class Wire:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    async def send_bytes(self, data: bytes) -> None:
        self.events.append(("audio", len(data)))

    async def send_text(self, text: str) -> None:
        message = json.loads(text)
        self.events.append((message["type"], message))

    def count(self, kind: str) -> int:
        return sum(1 for k, _ in self.events if k == kind)


def build(
    stt: FakeSTT,
    brain: FakeBrain | MlxBrain,
    scores: list[float],
    *,
    cfg: Settings | None = None,
    speculative: bool = True,
    speech_chunks: int = 1,
):
    wire, mouth = Wire(), FakeMouth(speech_chunks)
    values = iter(scores)
    detector = SpeechDetector(lambda window: next(values, QUIET))
    conversation = Conversation(
        wire.send_bytes,
        wire.send_text,
        stt=stt,
        tts=mouth,
        brain=brain,
        detector=detector,
        settings=cfg,
        clips=ClipBank(),
        speculative=speculative,
    )
    return conversation, wire, mouth


async def feed(conversation: Conversation, windows: int) -> None:
    for _ in range(windows):
        await conversation.feed_mic(WINDOW)
        await asyncio.sleep(0)


async def until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


async def test_a_turn_is_dictated_answered_and_spoken() -> None:
    stt = FakeSTT(["yarınki toplantı kaçta başlıyor"], volatile="yarınki toplantı kaçta başlıyor")
    brain = FakeBrain("Saat üçte başlıyor.", "Hazır mısın?")
    conversation, wire, mouth = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    await feed(conversation, 22)
    await until(
        lambda: brain.calls[-1][0] == "yarınki toplantı kaçta başlıyor" if brain.calls else False
    )
    await until(lambda: mouth.texts.count("Hazır mısın?") >= 1 and wire.count("speech") >= 2)
    assert [t for t in mouth.texts if t not in conversation._clips._clips] == [
        "Saat üçte başlıyor.",
        "Hazır mısın?",
    ]
    states = [e["state"] for k, e in wire.events if k == "state"]  # type: ignore[index]
    assert states[:3] == ["listening", "listening", "thinking"] or "thinking" in states
    await conversation.aclose()


class WarmBrain(FakeBrain):
    warmed = 0

    async def keep_warm(self) -> None:
        self.warmed += 1


async def test_an_idle_conversation_runs_its_engines_and_a_turn_holds_that_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(conversation_module, "_KEEP_WARM_S", 0.01)
    monkeypatch.setattr(conversation_module, "_PUT_AWAY_S", 0.0)  # every round counts as slow
    caplog.set_level(logging.INFO, logger="cadence.local")
    brain = WarmBrain("Merhaba.")
    conversation, _, _ = build(FakeSTT([]), brain, [SPEECH] * 200)
    await conversation.start()
    await until(lambda: brain.warmed >= 2)  # nobody speaks: the engines are run
    assert "engines were put away while idle" in caplog.text
    await feed(conversation, 4)  # the user starts to speak
    warmed = brain.warmed
    await asyncio.sleep(0.05)
    assert brain.warmed == warmed  # the turn runs them itself
    await conversation.aclose()


async def test_an_answer_held_for_the_user_leaves_the_engines_idle_and_they_are_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(conversation_module, "_KEEP_WARM_S", 0.01)
    brain = WarmBrain("Olur.")
    stt = FakeSTT(["Dot, bekle."], delay=0)
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14, speech_chunks=8)
    await conversation.start()
    try:
        await conversation.session.say("Bir zamanlar bir çocuk varmış.")
        await until(lambda: conversation.session.playing)
        await feed(conversation, 22)
        await until(lambda: wire.count("pause") == 1)
        held_with = brain.warmed
        await until(lambda: brain.warmed > held_with)
        assert conversation.session.waiting
    finally:
        await conversation.aclose()


async def test_a_failing_keep_warm_round_is_reported_once_and_the_conversation_goes_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class BrokenBrain(FakeBrain):
        tried = 0

        async def keep_warm(self) -> None:
            self.tried += 1
            raise RuntimeError("the model is gone")

    monkeypatch.setattr(conversation_module, "_KEEP_WARM_S", 0.01)
    stt = FakeSTT(["bugün hava nasıl olacak"], volatile="bugün hava nasıl olacak")
    brain = BrokenBrain("Güneşli olacak.")
    conversation, _, mouth = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    await until(lambda: "a keep-warm round failed" in caplog.text)
    await asyncio.sleep(0.05)
    assert brain.tried == 1
    await feed(conversation, 22)
    await until(lambda: "Güneşli olacak." in mouth.texts)
    await conversation.aclose()


async def test_the_dictation_hears_audio_only_while_somebody_speaks() -> None:
    stt = FakeSTT(["merhaba"])
    conversation, _, _ = build(stt, FakeBrain("Merhaba."), [QUIET] * 20)
    await conversation.start()
    await feed(conversation, 20)
    assert stt.fed == 0
    await conversation.aclose()


async def test_the_opener_plays_at_the_end_of_the_turn_before_the_answer_exists() -> None:
    stt = FakeSTT(["bugün hava nasıl olacak dersin"], volatile="bugün hava nasıl olacak")
    brain = FakeBrain("Güneşli.", delay=0.3)  # a slow answer
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    for phrase in marker_phrases(local_locale("tr-TR", voice_tr.LOCAL)):
        conversation._clips.add(phrase, CHUNK[: len(CHUNK) // 2])
    conversation.coordinator.backchannel_audio_ready = True
    await feed(conversation, 22)
    await until(lambda: wire.count("audio") >= 1)
    first_audio_at = next(i for i, (k, _) in enumerate(wire.events) if k == "audio")
    assert (
        not brain.calls or brain.calls[-1][0]
    )  # the brain was asked, the answer is still 300 ms away
    assert wire.events[first_audio_at][1] == len(CHUNK) // 2  # the first sound is the short opener
    # measured from the end of the speech: the detector's own silence plus a few milliseconds
    assert conversation.opener_ms
    assert conversation.opener_ms[0] < 1000 * 0.32 + 100
    await conversation.aclose()


async def test_a_final_text_that_differs_replaces_the_speculated_reply() -> None:
    stt = FakeSTT(["yarın hava nasıl olacak"], volatile="yarın hava")
    brain = FakeBrain("Bakıyorum.", delay=0.01)
    conversation, _, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    await feed(conversation, 22)
    await until(lambda: len(brain.calls) >= 2)
    assert [call[0] for call in brain.calls] == ["yarın hava", "yarın hava nasıl olacak"]
    await conversation.aclose()


def count_starts(conversation: Conversation) -> list[str]:
    """Every text the reply was started on: one means the draft was reused at the commit."""
    started: list[str] = []
    original = conversation._ensure_reply

    async def counted(text: str, notes: list[str]) -> None:
        before = conversation._started
        await original(text, notes)
        if conversation._started != before:  # a reuse returns without starting a reply
            started.append(text)

    conversation._ensure_reply = counted  # type: ignore[method-assign]
    return started


async def test_a_held_pause_starts_the_answer_before_the_turn_is_decided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smart Turn holds the turn open, but the answer is thought up during the wait."""
    monkeypatch.setattr(conversation_module, "_KEEP_WARM_S", 3600.0)

    stt = FakeSTT(["yarın hava nasıl olacak"])
    engine = FakeEngine(["Güneşli olacak."])
    brain = MlxBrain(engine, copy=voice_tr.LOCAL)
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 40)
    conversation.use_turn_judge(lambda _: 0.6)  # complete, not sure: the pause is held
    starts = count_starts(conversation)
    await conversation.start()
    warmed = len(engine.fed)  # the persona read at start-up
    await feed(conversation, 8 + 10)  # 384 ms of quiet: the turn is still held open
    await until(lambda: sum(1 for n in engine.fed[warmed:] if n > 2) == 1)  # thinking already
    assert not conversation._committed.is_set()
    assert wire.count("audio") == 0  # and nothing is said before the turn is decided
    await feed(conversation, 40)  # the fallback ends the turn
    await until(lambda: wire.count("audio") >= 1)
    assert conversation._committed.is_set()
    assert starts == ["yarın hava nasıl olacak"]  # one draft, reused at the commit
    await conversation.aclose()


async def test_a_held_pause_whose_words_end_a_sentence_starts_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smart Turn can miss a finished line; the dictation's question mark is the second voice."""
    monkeypatch.setattr(conversation_module, "_KEEP_WARM_S", 3600.0)

    stt = FakeSTT(["yarın hava nasıl olacak?"])
    engine = FakeEngine(["Güneşli olacak."])
    brain = MlxBrain(engine, copy=voice_tr.LOCAL)
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 40)
    conversation.use_turn_judge(lambda _: 0.02)  # the model says unfinished
    starts = count_starts(conversation)
    await conversation.start()
    warmed = len(engine.fed)
    await feed(conversation, 8 + 14)  # 448 ms of quiet: held, and already thinking
    await until(lambda: sum(1 for n in engine.fed[warmed:] if n > 2) == 1)
    assert not conversation._committed.is_set()
    assert wire.count("audio") == 0
    await feed(conversation, 8)  # 704 ms: the finished words end the turn before the fallback
    await until(lambda: wire.count("audio") >= 1)
    assert conversation._committed.is_set()
    assert starts == ["yarın hava nasıl olacak?"]  # the draft is the reply, not a second try
    await conversation.aclose()


async def test_a_finished_line_shortens_the_pause_even_when_dictation_was_first() -> None:
    """The final words often arrive while the pause is still being judged; both orders count."""

    stt = FakeSTT(["yarın hava nasıl olacak?"], delay=0.0)
    brain = FakeBrain("Güneşli.")
    conversation, _, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 40)
    conversation.use_turn_judge(lambda _: (time.sleep(0.05), 0.02)[1])  # the words land first
    await conversation.start()
    await feed(conversation, 8 + 20)  # 640 ms of quiet: 600 is enough, 1.2 s is not
    await until(lambda: conversation._committed.is_set())
    await conversation.aclose()


async def test_a_held_pause_without_a_finished_line_waits_without_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(conversation_module, "_KEEP_WARM_S", 3600.0)
    stt = FakeSTT(["yarın hava nasıl olacak"])
    engine = FakeEngine(["Güneşli olacak."])
    brain = MlxBrain(engine, copy=voice_tr.LOCAL)
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 40)
    conversation.use_turn_judge(lambda _: 0.02)
    starts = count_starts(conversation)
    await conversation.start()
    warmed = len(engine.fed)
    await feed(conversation, 8 + 30)  # 960 ms of quiet, the turn still open
    assert len(engine.fed) == warmed  # no words to answer yet
    assert wire.count("audio") == 0
    await feed(conversation, 10)
    await until(lambda: wire.count("audio") >= 1)
    assert starts == ["yarın hava nasıl olacak"]
    await conversation.aclose()


async def test_a_final_text_that_says_the_same_does_not_restart_the_reply() -> None:
    stt = FakeSTT(["yarın hava nasıl olacak"], volatile="yarın hava nasıl olacak")
    brain = FakeBrain("Bakıyorum.")
    conversation, _, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    await feed(conversation, 22)
    await asyncio.sleep(0.2)
    assert len(brain.calls) == 1
    await conversation.aclose()


async def test_noise_that_dictation_does_not_recognize_is_not_a_turn() -> None:
    stt = FakeSTT([""])
    brain = FakeBrain("Merhaba.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 3 + [QUIET] * 14)
    await conversation.start()
    await feed(conversation, 17)
    await asyncio.sleep(0.2)
    assert brain.calls == []
    assert wire.count("audio") == 0
    await conversation.aclose()


async def test_speaking_over_the_agent_stops_it_and_the_next_reply_remembers_where_it_was() -> None:
    cfg = Settings(opener_enabled=False, filler_enabled=False)
    stt = FakeSTT(
        ["uzun bir şey anlat bana", "dur dur bir dakika"], volatile="uzun bir şey anlat bana"
    )
    long_answer = "Bir varmış bir yokmuş, evvel zaman içinde bir köyde yaşayan bir çocuk."
    brain = FakeBrain(long_answer, "Devamı da var.")
    scores = [SPEECH] * 8 + [QUIET] * 14 + [QUIET] * 4 + [SPEECH] * 8 + [QUIET] * 14
    conversation, wire, _ = build(stt, brain, scores, cfg=cfg, speech_chunks=10)
    await conversation.start()
    await feed(conversation, 22)
    await until(lambda: wire.count("speech") >= 2 and conversation.session.playing)
    await asyncio.sleep(0.5)  # far enough in for the heard words to be worth a note
    await feed(conversation, 12)  # the user starts talking while the speech plays
    assert wire.count("gate") == 1
    assert wire.count("stop") == 0
    await feed(conversation, 14)
    await until(lambda: len(brain.calls) >= 2)
    assert wire.count("stop") == 1
    assert brain.calls[1][0].startswith("dur dur")
    assert any("yarıda kesildi" in note for note in brain.calls[1][1])
    await conversation.aclose()


async def test_a_backchannel_is_played_at_a_pause_inside_a_long_turn() -> None:
    cfg = Settings(backchannel_min_speech_s=0.0, backchannel_min_clause_words=3)
    stt = FakeSTT(
        ["bugün işte çok yorgun hissettim"] * 3, volatile="bugün işte çok yorgun hissettim"
    )
    brain = FakeBrain("Anlıyorum.")
    scores = [SPEECH] * 8 + [QUIET] * 6 + [SPEECH] * 8 + [QUIET] * 14
    conversation, wire, _ = build(stt, brain, scores, cfg=cfg)
    await conversation.start()
    for phrase in ("hı hı", "hmm", "evet", "anladım", "tabii", "anlıyorum"):
        conversation._clips.add(phrase, CHUNK[: len(CHUNK) // 4])
    for phrase in ("üzüldüm", "of", "ah"):
        conversation._clips.add(phrase, CHUNK[: len(CHUNK) // 4])
    for function_phrases in conversation.coordinator.picker._pools.values():
        for phrase in function_phrases:
            conversation._clips.add(phrase, CHUNK[: len(CHUNK) // 4])
    conversation.coordinator.backchannel_audio_ready = True
    await feed(
        conversation, 14
    )  # speech, then a pause of 6 windows (192 ms) in the middle of the turn
    await until(lambda: wire.count("audio") >= 1)
    assert wire.events[[k for k, _ in wire.events].index("audio")][1] == len(CHUNK) // 4
    assert not conversation.session.playing  # a clip is not the agent talking
    await conversation.aclose()


async def test_after_a_backchannel_the_answer_is_not_delayed_and_no_opener_piles_on() -> None:
    cfg = Settings(backchannel_min_speech_s=0.0, backchannel_min_clause_words=3)
    text = "bugün işte çok yorgun hissettim"
    stt = FakeSTT([text], volatile=text)
    brain = FakeBrain("Anlıyorum.")
    scores = [SPEECH] * 8 + [QUIET] * 14  # one pause that ends the turn
    conversation, _wire, _ = build(stt, brain, scores, cfg=cfg)
    await conversation.start()
    for phrases in conversation.coordinator.picker._pools.values():
        for item in phrases:
            conversation._clips.add(item, CHUNK[: len(CHUNK) // 4])
    conversation.coordinator.backchannel_audio_ready = True
    await feed(conversation, 22)
    await until(lambda: len(brain.calls) >= 1, 1.0)  # no hold: the reply starts at once
    assert any(d.decision == "backchannel" and d.acted for d in conversation.coordinator.trace)
    assert conversation.opener_ms == []  # the "hı hı" was the acknowledgement
    await conversation.aclose()


async def test_a_finished_question_is_answered_at_the_pause_without_waiting_for_the_end() -> None:
    text = "yarın hava nasıl olacak"
    stt = FakeSTT([text], volatile=text)
    brain = FakeBrain("Bilmiyorum, bakamıyorum.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 7)  # a pause, no end
    await conversation.start()
    await feed(conversation, 15)
    await until(lambda: wire.count("audio") >= 1, 1.0)  # spoken before the turn's end
    assert brain.calls[0][0] == text
    captions = [e for k, e in wire.events if k == "caption" and e["who"] == "user"]  # type: ignore[index]
    assert len(captions) == 1  # one line per turn on the page, not one per attempt
    await conversation.aclose()


async def test_a_statement_still_waits_for_the_end_of_the_turn() -> None:
    text = "bugün işte çok yoruldum"
    stt = FakeSTT([text], volatile=text)
    brain = FakeBrain("Geçmiş olsun.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 7)
    await conversation.start()
    await feed(conversation, 15)
    await asyncio.sleep(0.2)
    assert wire.count("audio") == 0  # prepared, maybe, but not said
    await conversation.aclose()


async def test_side_question_stays_silent_then_a_direct_question_is_answered() -> None:
    aside = "Zeynep su'yu bana uzatır mısın?"
    direct = "Dot, bana bir fikir verir misin?"
    stt = FakeSTT([aside, direct], volatile=aside)
    brain = FakeBrain("Tabii.")
    conversation, wire, _ = build(stt, brain, ([SPEECH] * 8 + [QUIET] * 14) * 2)
    await conversation.start()
    try:
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") >= 1)
        assert not brain.calls
        assert wire.count("audio") == 0
        await feed(conversation, 22)
        await until(lambda: wire.count("audio") >= 1)
        assert [line for line, _ in brain.calls] == [direct]
    finally:
        await conversation.aclose()


async def test_brief_agreement_resumes_the_queue_but_stop_discards_it() -> None:
    stt = FakeSTT(["Evet.", "Dot, dur!"])
    brain = FakeBrain("Unwanted reply")
    scores = ([SPEECH] * 8 + [QUIET] * 14) * 2
    conversation, wire, _ = build(stt, brain, scores, speech_chunks=20)
    await conversation.start()
    try:
        await conversation.session.say("Biraz daha anlatayım.")
        await until(lambda: conversation.session.playing)
        await feed(conversation, 22)
        await until(lambda: wire.count("resume") == 1)
        assert not wire.count("stop")
        assert conversation.session.playing
        await feed(conversation, 22)
        await until(lambda: wire.count("stop") == 1)
        assert not conversation.session.playing
        assert wire.count("resume") == 1
        assert not brain.calls
    finally:
        await conversation.aclose()


async def test_corrected_side_talk_cancels_the_speculative_answer_before_audio() -> None:
    stt = FakeSTT(["Oğlum, montunu giy."], volatile="Bugün montunu")
    brain = FakeBrain("This must stay silent.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    try:
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 1)
        assert brain.calls
        assert wire.count("speech") == 0
        assert wire.count("audio") == 0
    finally:
        await conversation.aclose()


async def test_an_oversized_opener_cannot_queue_ahead_of_the_answer() -> None:
    question = "Yarın akşam ne pişirsem?"
    conversation, wire, _ = build(
        FakeSTT([question]), FakeBrain("Makarna."), [SPEECH] * 8 + [QUIET] * 14
    )
    await conversation.start()
    try:
        for phrase in marker_phrases(local_locale("tr-TR", voice_tr.LOCAL)):
            conversation._clips.add(phrase, CHUNK * 10)
        await feed(conversation, 22)
        await until(lambda: wire.count("speech") == 2)
        assert [size for kind, size in wire.events if kind == "audio"] == [len(CHUNK)]
    finally:
        await conversation.aclose()


async def test_a_mid_question_pause_keeps_one_turn_until_the_voice_finishes() -> None:
    first = "Yarın nereye gideceğimi"
    second = "henüz bilmiyorum"
    stt = FakeSTT([first, second], delay=0)
    brain = FakeBrain("Birlikte düşünelim.")
    scores = [SPEECH] * 8 + [QUIET] * 31 + [SPEECH] * 8 + [QUIET] * 10
    conversation, wire, _ = build(stt, brain, scores, cfg=Settings(opener_enabled=False))
    sizes: list[int] = []
    probabilities = iter([0.1, 0.99])

    def judge(samples: np.ndarray) -> float:
        sizes.append(len(samples))
        return next(probabilities)

    conversation.use_turn_judge(judge)
    await conversation.start()
    try:
        await feed(conversation, 39)
        assert not brain.calls
        assert wire.count("caption") == 0
        assert wire.count("audio") == 0
        await feed(conversation, 18)
        await until(lambda: wire.count("speech") == 2)
        assert wire.count("audio") == 1
        assert sizes[1] > sizes[0]
        assert [line for line, _ in brain.calls] == [f"{first} {second}"]
        assert wire.count("caption") == 2
    finally:
        await conversation.aclose()


async def test_a_low_score_expires_even_when_silence_arrives_in_one_packet() -> None:
    stt = FakeSTT(["Bugün biraz dalgınım"], delay=0)
    brain = FakeBrain("Dinliyorum.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 38)
    conversation.use_turn_judge(lambda samples: 0.1)
    await conversation.start()
    try:
        await conversation.feed_mic(WINDOW * (8 + 37))
        assert conversation._detector.speaking
        assert not brain.calls
        await conversation.feed_mic(WINDOW)
        await until(lambda: wire.count("speech") == 2)
        assert [line for line, _ in brain.calls] == ["Bugün biraz dalgınım"]
    finally:
        await conversation.aclose()


async def test_uncertain_room_followup_stays_separate_from_the_next_request() -> None:
    stt = FakeSTT(["Selin kapıyı kapatır mısın", "Evet onu da", "Dot, iki kere iki kaç"], delay=0)
    brain = FakeBrain("Dört.")
    conversation, wire, _ = build(stt, brain, ([SPEECH] * 8 + [QUIET] * 14) * 3)
    scores = iter([0.99, 0.1, 0.99])
    conversation.use_turn_judge(lambda samples: next(scores))
    await conversation.start()
    try:
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 1)
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 2)
        assert not brain.calls
        assert wire.count("audio") == 0
        await feed(conversation, 22)
        await until(lambda: wire.count("speech") == 2)
        assert [line for line, _ in brain.calls] == ["Dot, iki kere iki kaç"]
    finally:
        await conversation.aclose()


def test_listening_marker_keeps_both_syllables_and_the_pause_between_them() -> None:
    quiet = bytes(protocol.SPEAKER_RATE // 100 * 2)
    syllable = np.full(protocol.SPEAKER_RATE // 8, 4000, dtype="<i2").tobytes()
    sound = syllable + quiet * 12 + syllable
    assert trim_marker(quiet * 18 + sound + quiet * 54) == quiet * 3 + sound + quiet * 6


async def test_explicit_wait_survives_side_talk_until_the_user_resumes_the_same_audio() -> None:
    lines = [
        "Bir saniye bekle",
        "Selin kapıyı kapatır mısın",
        "Evet onu da",
        "Evet",
        "Tamam devam et",
    ]
    brain = FakeBrain("This must never be generated.")
    scores = ([SPEECH] * 8 + [QUIET] * 14) * len(lines)
    conversation, wire, _ = build(FakeSTT(lines, delay=0), brain, scores, speech_chunks=8)
    await conversation.start()
    try:
        await conversation.session.say("Bir zamanlar bir çocuk varmış.")
        await until(lambda: conversation.session.playing)
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 1)
        assert wire.count("pause") == 1
        await asyncio.sleep(0.85)  # longer than the entire queued clip
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 2)
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 3)
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 4)
        assert conversation.session.held
        assert not wire.count("resume")
        await feed(conversation, 22)
        await until(lambda: wire.count("resume") == 1)
        assert wire.count("audio") == 8  # the same audio: nothing was synthesized again
        assert wire.count("stop") == 0
        assert not brain.calls
    finally:
        await conversation.aclose()


async def test_a_real_request_replaces_a_paused_answer_even_with_a_resume_prefix() -> None:
    question = "Devam et demedim, başka bir konu konuşalım."
    brain = FakeBrain("Olur.")
    scores = ([SPEECH] * 8 + [QUIET] * 14) * 2
    conversation, wire, _ = build(
        FakeSTT(["Dot, bekle.", question], delay=0), brain, scores, speech_chunks=8
    )
    await conversation.start()
    try:
        await conversation.session.say("Masal başlıyor.")
        await until(lambda: conversation.session.playing)
        await feed(conversation, 22)
        await until(lambda: wire.count("caption") == 1)
        assert conversation.session.held
        await feed(conversation, 22)
        await until(lambda: wire.count("speech") == 4)
        assert wire.count("stop") == 1
        assert wire.count("resume") == 0
        assert [line for line, _ in brain.calls] == [question]
    finally:
        await conversation.aclose()


async def test_a_reply_over_the_last_moment_of_an_answer_is_an_ordinary_turn() -> None:
    cfg = Settings(opener_enabled=False, filler_enabled=False)
    stt = FakeSTT(["bugün hava nasıl", "peki yarın nasıl olacak"], volatile="bugün hava nasıl")
    brain = FakeBrain("Bugün hava çok güzel, dışarı çıkabilirsin.")
    scores = ([SPEECH] * 8 + [QUIET] * 14) * 2
    conversation, wire, _ = build(stt, brain, scores, cfg=cfg, speech_chunks=10)  # one second
    await conversation.start()
    try:
        await feed(conversation, 22)
        await until(lambda: wire.count("speech") >= 2 and conversation.session.playing)
        await asyncio.sleep(0.5)  # half a second of the answer is left
        await feed(conversation, 8)  # the user starts to reply over it
        assert conversation.session.playing
        assert wire.count("gate") == 0
        await asyncio.sleep(0.6)  # the answer has played out
        await feed(conversation, 14)
        await until(lambda: len(brain.calls) >= 2)
        assert wire.count("gate") == 0
        assert wire.count("stop") == 0
        assert brain.calls[1][0] == "peki yarın nasıl olacak"
        assert not any("yarıda kesildi" in note for note in brain.calls[1][1])
    finally:
        await conversation.aclose()


async def test_a_pace_change_keeps_the_matching_draft_until_commit() -> None:
    text = "bugün erken kalkıp okula kadar yürüyerek gittim"
    stt = FakeSTT([text], delay=0)
    brain = FakeBrain("Ne güzel.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 10)
    now = 0.0
    conversation._clock = lambda: now
    await conversation.start()
    try:
        await feed(conversation, 8)
        now = 1.6
        await feed(conversation, 5)
        await until(lambda: bool(brain.calls))
        assert not wire.count("audio")
        now += 0.16
        await feed(conversation, 5)
        await until(lambda: wire.count("speech") == 2)
        assert brain.calls == [(text, [TURKISH.pace_hints[Pace.FAST]])]
    finally:
        await conversation.aclose()


async def test_an_empty_final_withdraws_a_partial_question_before_playback() -> None:
    stt = FakeSTT([""], volatile="bu akşam ne pişirsem")
    brain = FakeBrain("Unwanted reply.")
    conversation, wire, _ = build(stt, brain, [SPEECH] * 8 + [QUIET] * 14)
    await conversation.start()
    try:
        await feed(conversation, 22)
        await until(lambda: bool(brain.calls))
        assert conversation._finish is not None
        await asyncio.wait_for(conversation._finish, timeout=1)
        assert not conversation._reply_alive
        assert wire.count("caption") == wire.count("speech") == wire.count("audio") == 0
    finally:
        await conversation.aclose()


async def test_an_opener_must_fit_the_time_left_before_the_expected_reply() -> None:
    text = "bu akşam ne pişirsem"
    conversation, wire, _ = build(
        FakeSTT([text]), FakeBrain("Makarna."), [SPEECH] * 8 + [QUIET] * 14
    )
    conversation.use_turn_judge(lambda samples: 0.99)
    await conversation.start()
    try:
        for t in (1.0, 2.0):
            conversation.coordinator.handle(ReplyLatencyMeasured(t=t, latency_ms=570))
        for phrase in voice_tr.LOCAL.openers:
            conversation._clips.add(phrase, CHUNK * 3)
        await feed(conversation, 22)
        await until(lambda: wire.count("speech") == 2)
        assert any(d.decision == "opener" and d.acted for d in conversation.coordinator.trace)
        assert wire.count("audio") == 1
        assert not conversation.opener_ms
    finally:
        await conversation.aclose()


async def test_ready_local_answer_skips_even_a_short_opener_but_waits_for_commit() -> None:
    brain = MlxBrain(FakeEngine(["Warm-up."]), copy=voice_tr.LOCAL)
    conversation, wire, mouth = build(
        FakeSTT(["Bir haftada kaç gün var?"], delay=0), brain, [SPEECH] * 8 + [QUIET] * 10
    )
    conversation.use_turn_judge(lambda samples: 0.99)
    await conversation.start()
    try:
        for phrase in voice_tr.LOCAL.openers:
            conversation._clips.add(phrase, CHUNK)
        await feed(conversation, 13)
        await until(lambda: brain.draft_ready)
        assert not wire.count("audio")
        assert not brain._history
        await feed(conversation, 5)
        await until(lambda: wire.count("speech") == 2)
        assert wire.count("audio") == 1
        assert mouth.texts[-1] == "Yedi gün."
        assert not brain.draft_ready
    finally:
        await conversation.aclose()
