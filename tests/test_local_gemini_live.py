"""The Gemini Live bridge without the network: setup message, interruption, a lost session."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import itertools
import json
from typing import Any

import pytest

from cadence.local import gemini_live
from cadence.local.gemini_live import ASK_DOT, GeminiLiveConversation, setup_message
from cadence.local.speech_gate import SpeechGate
from cadence.locales import voice_tr


def test_setup_asks_for_audio_transcripts_and_fast_turns() -> None:
    setup = setup_message("gemini-4-live", None, with_work=True)["setup"]
    assert setup["model"] == "models/gemini-4-live"
    assert setup["generationConfig"] == {"responseModalities": ["AUDIO"]}
    assert setup["systemInstruction"]["parts"][0]["text"] == voice_tr.LIVE_PERSONA
    assert "inputAudioTranscription" in setup
    assert "outputAudioTranscription" in setup
    detection = setup["realtimeInputConfig"]["automaticActivityDetection"]
    assert detection["endOfSpeechSensitivity"] == "END_SENSITIVITY_HIGH"
    assert 0 < detection["silenceDurationMs"] <= 500


def test_dot_is_a_non_blocking_tool_only_when_wired() -> None:
    with_dot = setup_message("gemini-4-live", None, with_work=True)["setup"]
    assert with_dot["tools"] == [{"functionDeclarations": [ASK_DOT]}]
    assert ASK_DOT["behavior"] == "NON_BLOCKING"
    assert "tools" not in setup_message("gemini-4-live", None, with_work=False)["setup"]


def test_talk_only_persona_says_there_is_no_tool() -> None:
    from cadence.locales import voice_en, voice_tr

    for copy in (voice_tr.COPY, voice_en.COPY):
        alone = setup_message("gemini-4-live", None, with_work=False, copy=copy)["setup"]
        wired = setup_message("gemini-4-live", None, with_work=True, copy=copy)["setup"]
        alone_text = alone["systemInstruction"]["parts"][0]["text"]
        wired_text = wired["systemInstruction"]["parts"][0]["text"]
        assert copy.no_work
        assert alone_text.endswith(copy.no_work)
        assert copy.no_work not in wired_text
        assert "tools" not in alone


def test_a_voice_is_named_with_turkish() -> None:
    generation = setup_message("gemini-4-live", "Kore", with_work=False)["setup"][
        "generationConfig"
    ]
    voice = generation["speechConfig"]
    assert voice["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert voice["languageCode"] == "tr-TR"


def test_the_key_never_goes_in_the_url() -> None:
    assert "key=" not in gemini_live.URL


class FakeWs:
    closed = False

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_str(self, text: str) -> None:
        self.sent.append(json.loads(text))


class Page:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.audio = 0

    async def send_bytes(self, pcm: bytes) -> None:
        self.events.append("pcm")
        self.audio += len(pcm)

    async def send_text(self, text: str) -> None:
        message = json.loads(text)
        kind = message["type"]
        self.events.append(f"{kind}:{message.get('state') or message.get('phase') or ''}")


def audio(pcm: bytes = b"\0\0" * 240) -> dict[str, Any]:
    data = base64.b64encode(pcm).decode()
    return {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": data}}


def bridge(ask_dot: Any = None) -> tuple[GeminiLiveConversation, Page, FakeWs]:
    page = Page()
    conversation = GeminiLiveConversation(page.send_bytes, page.send_text, work=ask_dot)
    ws = FakeWs()
    conversation._ws = ws
    return conversation, page, ws


@pytest.mark.parametrize(("voice", "asked"), [(None, True), ("Kore", True), ("Puck", False)])
async def test_the_page_plays_listening_sounds_only_in_the_voice_they_were_recorded_in(
    monkeypatch: pytest.MonkeyPatch, voice: str | None, asked: bool
) -> None:
    page = Page()
    conversation = GeminiLiveConversation(page.send_bytes, page.send_text, voice=voice)

    async def connect() -> None:
        return None

    monkeypatch.setattr(conversation, "_connect", connect)
    await conversation.start()
    assert ("acks:" in page.events) is asked
    assert page.events[-1] == "state:listening"


async def test_audio_riding_with_an_interruption_is_dropped() -> None:
    conversation, page, _ = bridge()
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})
    page.events.clear()
    cut = {"interrupted": True, "modelTurn": {"parts": [audio()]}}
    await conversation._handle({"serverContent": cut})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})
    assert page.events == ["stop:", "speech:end", "state:listening"]


async def test_the_users_new_words_open_the_next_answer() -> None:
    conversation, page, _ = bridge()
    await conversation._handle({"serverContent": {"interrupted": True}})
    await conversation._handle({"serverContent": {"inputTranscription": {"text": "dur"}}})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})
    assert page.audio > 0
    assert page.events[-2:] == ["speech:start", "pcm"]


async def test_a_line_dot_stays_silent_on_is_closed_and_not_carried_into_the_next() -> None:
    conversation, _, _ = bridge()
    captions: list[tuple[str, bool]] = []

    async def send_text(text: str) -> None:
        message = json.loads(text)
        if message["type"] == "caption":
            captions.append((message["text"], message["final"]))

    conversation._send_text = send_text  # type: ignore[method-assign]
    words = {"inputTranscription": {"text": "Oğlum, sesi kıs."}}
    await conversation._handle({"serverContent": words})
    await conversation._handle({"serverContent": {"turnComplete": True}})  # Dot said nothing
    await conversation._handle({"serverContent": {"inputTranscription": {"text": "Dot, bak."}}})
    assert captions == [
        ("Oğlum, sesi kıs.", False),
        ("Oğlum, sesi kıs.", True),
        ("Dot, bak.", False),
    ]


async def test_a_lost_session_silences_the_page_and_reconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation, page, _ = bridge()
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})
    opened: list[int] = []

    async def connect() -> None:
        opened.append(1)

    monkeypatch.setattr(conversation, "_connect", connect)
    await conversation._lost()
    assert page.events[-3:] == ["stop:", "speech:end", "state:listening"]
    assert opened == [1]


async def test_a_tool_call_hands_dots_answer_back_when_idle() -> None:
    asked: list[str] = []

    async def ask_dot(request: str, on_status: Any = None) -> str:
        asked.append(request)
        return "iki toplantı var"

    conversation, _, ws = bridge(ask_dot)
    call = {"id": "c1", "name": "ask_dot", "args": {"request": "yarın ne var"}}
    await conversation._handle({"toolCall": {"functionCalls": [call]}})
    await asyncio.gather(*conversation._tasks)
    assert asked == ["yarın ne var"]
    response = ws.sent[-1]["toolResponse"]["functionResponses"][0]
    assert response["id"] == "c1"
    assert response["response"] == {"result": "iki toplantı var", "scheduling": "WHEN_IDLE"}


def fast_work_lines(monkeypatch: pytest.MonkeyPatch, waiting_s: float = 10.0) -> None:
    """Scaled down 20 times: a line after 50 ms of quiet, checked every 5 ms."""
    monkeypatch.setattr(gemini_live, "WORK_TICK_S", 0.005)
    monkeypatch.setattr(gemini_live, "WORK_QUIET_S", 0.05)
    monkeypatch.setattr(gemini_live, "WORK_WAITING_S", waiting_s)


def tool_responses(ws: FakeWs) -> list[dict[str, Any]]:
    return [m["toolResponse"]["functionResponses"][0] for m in ws.sent]


async def test_a_quiet_dot_gets_a_line_with_the_request_then_dots_newest_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast_work_lines(monkeypatch)

    async def ask_dot(_: str, on_status: Any = None) -> str:
        await asyncio.sleep(0.08)  # the request goes out as the first line at 50 ms
        conversation._speaking = True  # Dot says it
        await asyncio.sleep(0.02)
        conversation._speaking = False
        await on_status("Gelen kutuna bakıyorum.")
        await on_status("Faturaya bakıyorum.")  # the newer line replaces it
        await on_status("   ")  # nothing to say
        await asyncio.sleep(0.15)  # told after 50 ms of quiet
        await on_status("Bir tane önemli görünüyor.")  # too soon: the answer makes it stale
        return "bir fatura var"

    conversation, page, ws = bridge(ask_dot)
    call = {"id": "c5", "args": {"request": "maillerime bak"}}
    await conversation._handle({"toolCall": {"functionCalls": [call]}})
    await asyncio.gather(*conversation._tasks)
    responses = tool_responses(ws)
    assert [r.get("willContinue", False) for r in responses] == [True, True, False]
    assert "maillerime bak" in responses[0]["response"]["status"]
    assert "Faturaya bakıyorum." in responses[1]["response"]["status"]
    assert all(r["response"]["scheduling"] == "WHEN_IDLE" for r in responses)
    assert all(r["id"] == "c5" for r in responses)
    assert responses[2]["response"]["result"] == "bir fatura var"
    assert page.events.count("working:") == 2  # on, then off


async def test_a_line_the_model_has_not_begun_is_not_piled_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast_work_lines(monkeypatch, waiting_s=10.0)

    async def ask_dot(_: str, on_status: Any = None) -> str:
        await asyncio.sleep(0.08)  # the first line went out at 50 ms; the model is still silent
        await on_status("Takvimi açıyorum.")
        await asyncio.sleep(0.15)  # news, but no new line until the last one was heard
        return "tamam"

    conversation, _, ws = bridge(ask_dot)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c6", "args": {}}]}})
    await asyncio.gather(*conversation._tasks)
    assert [r.get("willContinue", False) for r in tool_responses(ws)] == [True, False]


async def test_no_progress_line_while_dot_is_audible(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_work_lines(monkeypatch, waiting_s=0.05)

    async def ask_dot(_: str, on_status: Any = None) -> str:
        await on_status("Takvimi açıyorum.")
        await asyncio.sleep(0.2)
        return "tamam"

    conversation, _, ws = bridge(ask_dot)
    conversation._speaking = True  # Dot talks the whole time: nothing to fill
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c7", "args": {}}]}})
    await asyncio.gather(*conversation._tasks)
    assert [r["response"].get("result") for r in tool_responses(ws)] == ["tamam"]


async def test_lines_with_no_news_rotate_and_wait_longer(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_work_lines(monkeypatch, waiting_s=0.1)

    async def ask_dot(_: str, on_status: Any = None) -> str:
        await asyncio.sleep(0.5)  # no status of its own
        return "tamam"

    page = Page()
    copy = dataclasses.replace(voice_tr.COPY, work_waiting=("bir", "iki", "üç"))
    conversation = GeminiLiveConversation(page.send_bytes, page.send_text, work=ask_dot, copy=copy)
    ws = FakeWs()
    conversation._ws = ws
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c8", "args": {}}]}})
    await asyncio.gather(*conversation._tasks)
    lines = [r["response"].get("status") for r in tool_responses(ws)][:-1]
    assert lines[0] == copy.work_started.format(request="")
    assert 2 <= len(lines) - 1 <= 5  # one each 100 ms of quiet after the first line at 50 ms
    assert lines[1:] == ["bir", "iki", "üç", "bir", "iki"][: len(lines) - 1]
    assert all(a != b for a, b in itertools.pairwise(lines))


async def test_the_page_hears_the_task_ended_even_when_dot_fails() -> None:
    sent: list[dict[str, Any]] = []

    async def broken(_: str, on_status: Any = None) -> str:
        raise RuntimeError("down")

    conversation, page, _ = bridge(broken)
    original = page.send_text

    async def send_text(text: str) -> None:
        sent.append(json.loads(text))
        await original(text)

    conversation._send_text = send_text
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c6", "args": {}}]}})
    await asyncio.gather(*conversation._tasks)
    assert [m["on"] for m in sent if m["type"] == "working"] == [True, False]


async def test_a_second_ask_dot_while_one_runs_is_answered_silently() -> None:
    release = asyncio.Event()
    asked: list[str] = []

    async def ask_dot(request: str, on_status: Any = None) -> str:
        asked.append(request)
        await release.wait()
        return "bitti"

    conversation, _, ws = bridge(ask_dot)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "a", "args": {}}]}})
    await asyncio.sleep(0)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "b", "args": {}}]}})
    busy = ws.sent[-1]["toolResponse"]["functionResponses"][0]
    assert busy["id"] == "b"
    assert busy["scheduling"] == "SILENT"
    release.set()
    await asyncio.gather(*conversation._tasks)
    assert len(asked) == 1


async def test_a_call_google_cancels_stops_dots_run() -> None:
    stopped: list[str] = []

    async def ask_dot(_: str, on_status: Any = None) -> str:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            stopped.append("run cancelled")
            raise
        return ""

    conversation, _, _ = bridge(ask_dot)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c9", "args": {}}]}})
    await asyncio.sleep(0)
    await conversation._handle({"toolCallCancellation": {"ids": ["c9"]}})
    await asyncio.gather(*conversation._tasks, return_exceptions=True)
    assert stopped == ["run cancelled"]
    assert conversation._calls == {}


async def test_the_microphone_reaches_google_only_through_the_speech_gate() -> None:
    feed = iter([0.1, 0.9, 0.9, 0.9, 0.9])
    gate = SpeechGate(lambda _: next(feed))
    page = Page()
    conversation = GeminiLiveConversation(page.send_bytes, page.send_text, speech_gate=gate)
    ws = FakeWs()
    conversation._ws = ws
    for _ in range(5):
        await conversation.feed_mic(b"\1\0" * 512)
    chunks = [base64.b64decode(m["realtimeInput"]["audio"]["data"]) for m in ws.sent]
    assert chunks[0] == bytes(1024)  # silence while the gate is shut
    assert chunks[-4:] == [b"\1\0" * 512] * 4  # the onset once it opened
    assert "gate:" in page.events


async def test_a_failing_dot_answers_with_the_locale_line() -> None:
    async def broken(_: str, on_status: Any = None) -> str:
        raise RuntimeError("down")

    conversation, _, ws = bridge(broken)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c2", "args": {}}]}})
    await asyncio.gather(*conversation._tasks)
    result = ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"]["result"]
    assert result == voice_tr.DOT_FAILED


def test_a_new_session_resumes_the_last_handle() -> None:
    assert setup_message("m", None, with_work=False)["setup"]["sessionResumption"] == {}
    resumed = setup_message("m", None, with_work=False, resume="h1")["setup"]
    assert resumed["sessionResumption"] == {"handle": "h1"}


async def test_the_resumption_handle_is_kept() -> None:
    conversation, _, _ = bridge()
    update = {"sessionResumptionUpdate": {"resumable": True, "newHandle": "h2"}}
    await conversation._handle(update)
    assert conversation._resume == "h2"
    await conversation._handle({"sessionResumptionUpdate": {"resumable": False}})
    assert conversation._resume == "h2"


def test_a_break_in_playback_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    conversation, _, _ = bridge()
    with caplog.at_level("INFO", logger="cadence.local"):
        conversation.note_played({"type": "played", "underruns": 0})
        conversation.note_played({"type": "played", "underruns": 1, "cushionMs": 150})
        conversation.note_played({"type": "played", "underruns": 1, "cushionMs": 150})
    assert [r.getMessage() for r in caplog.records] == [
        "playback ran dry (1 so far, cushion 150 ms)"
    ]


async def test_a_dot_answer_for_a_replaced_session_is_dropped() -> None:
    release = asyncio.Event()

    async def ask_dot(_: str, on_status: Any = None) -> str:
        await release.wait()
        return "geç cevap"

    conversation, _, ws = bridge(ask_dot)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c4", "args": {}}]}})
    await asyncio.sleep(0)
    conversation._session += 1  # a reconnect happened meanwhile
    release.set()
    await asyncio.gather(*conversation._tasks)
    assert ws.sent == []


async def test_the_page_is_told_when_gemini_stays_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation, page, _ = bridge()
    captions: list[str] = []
    original = page.send_text

    async def send_text(text: str) -> None:
        message = json.loads(text)
        if message["type"] == "caption":
            captions.append(message["text"])
        await original(text)

    conversation._send_text = send_text

    async def refuse() -> None:
        raise RuntimeError("down")

    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(conversation, "_connect", refuse)
    monkeypatch.setattr(gemini_live.asyncio, "sleep", no_wait)
    await conversation._lost()
    assert captions == [voice_tr.LIVE_UNREACHABLE]


async def test_closing_waits_for_a_task_in_flight() -> None:
    finished: list[str] = []

    async def slow(_: str, on_status: Any = None) -> str:
        try:
            await asyncio.sleep(10)
        finally:
            finished.append("cleaned up")
        return ""

    conversation, _, _ = bridge(slow)
    await conversation._handle({"toolCall": {"functionCalls": [{"id": "c3", "args": {}}]}})
    await asyncio.sleep(0)
    await conversation.aclose()
    assert finished == ["cleaned up"]


@pytest.mark.parametrize("bare", [False, True])
async def test_an_answer_to_a_line_calling_someone_else_is_dropped(bare: bool) -> None:
    from cadence.bench.baseline import BareGeminiLive

    page = Page()
    kind = BareGeminiLive if bare else GeminiLiveConversation
    conversation = kind(page.send_bytes, page.send_text)
    conversation._ws = FakeWs()
    words = {"inputTranscription": {"text": "Oğlum, ayakkabılarını giy."}}
    await conversation._handle({"serverContent": words})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})
    assert (page.audio == 0) is not bare  # the bench's bare arm has no such rule
    await conversation._handle({"serverContent": {"turnComplete": True}})
    await conversation._handle({"serverContent": {"inputTranscription": {"text": "Dot, bak."}}})
    page.audio = 0
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})
    assert page.audio > 0  # the next line, for Dot, is answered
