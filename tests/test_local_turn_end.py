"""Smart Turn ends the user's turn: the TurnTaker rules and the bridge's activityStart/End."""

from __future__ import annotations

import asyncio
import base64
import time
from typing import Any

import numpy as np

from cadence.local import gemini_live, turn_end
from cadence.local.gemini_live import GeminiLiveConversation, setup_message
from cadence.local.speech_gate import SpeechGate
from cadence.local.turn_end import TurnTaker
from cadence.locales import voice_tr
from test_local_gemini_live import FakeWs, Page


def taker(probability: float, *, calls: list[int] | None = None) -> TurnTaker:
    def judge(samples: np.ndarray) -> float:
        if calls is not None:
            calls.append(len(samples))
        return probability

    return TurnTaker(judge, check_ms=160, fallback_ms=1200)


def test_a_finished_sentence_ends_the_turn_at_the_first_pause() -> None:
    turn = taker(0.9)
    turn.start([b"\1\0" * 100])
    assert not turn.needs_judgement(64)  # too short a pause to judge
    assert turn.needs_judgement(96)  # judged a little before the pause is long enough
    assert not turn.decide(96, turn.judge()).end
    assert not turn.needs_judgement(128)  # once per pause
    verdict = turn.decide(160, None)
    assert verdict.end
    assert verdict.reason == "smart"


def test_a_pause_to_think_keeps_the_turn_until_the_fallback() -> None:
    turn = taker(0.1)
    turn.start([b"\1\0" * 100])
    assert not turn.decide(160, turn.judge()).end
    assert not turn.needs_judgement(480)  # judged once per pause
    assert not turn.decide(480, None).end
    verdict = turn.decide(1216, None)
    assert verdict.end
    assert verdict.reason == "silence"


def test_speaking_again_earns_a_new_judgement() -> None:
    turn = taker(0.1)
    turn.start([])
    turn.decide(160, turn.judge())
    assert not turn.needs_judgement(192)
    assert not turn.needs_judgement(0)  # the user goes on
    assert turn.needs_judgement(160)


def two_checks(scores: list[float]) -> TurnTaker:
    feed = iter(scores)
    return TurnTaker(lambda _: next(feed), check_ms=320, early_ms=200, fallback_ms=1200)


def test_a_sure_call_ends_the_turn_at_the_early_check() -> None:
    turn = two_checks([0.95])
    turn.add([b"\0\0" * 1600])
    assert not turn.needs_judgement(128)
    assert turn.needs_judgement(160)  # 200 ms less the lead
    assert not turn.decide(160, turn.judge()).end
    verdict = turn.decide(192, None)
    assert not verdict.end
    verdict = turn.decide(224, None)
    assert verdict.end
    assert verdict.reason == "smart"
    assert verdict.probability == 0.95


def test_a_comma_at_0_91_does_not_end_the_turn_early() -> None:
    # the highest a comma scored at the early check (EVALUATION.md, 2026-12-04)
    assert turn_end.EARLY_THRESHOLD > 0.91
    turn = two_checks([0.91, 0.91])
    turn.add([b"\0\0" * 1600])
    assert not turn.decide(160, turn.judge()).end
    assert not turn.decide(224, None).end
    assert not turn.decide(256, turn.judge()).end
    assert turn.decide(320, None).end  # the comma's pause is over by now: a real end


def test_a_likely_call_waits_for_the_second_check() -> None:
    turn = two_checks([0.7, 0.6])  # under the early bar, over the model's own
    turn.add([b"\0\0" * 1600])
    assert turn.needs_judgement(160)
    assert not turn.decide(160, turn.judge()).end
    assert not turn.decide(224, None).end  # 0.7 is not sure enough to end early
    assert not turn.needs_judgement(224)
    assert turn.needs_judgement(256)  # judged again, with more of the pause
    assert not turn.decide(256, turn.judge()).end
    assert turn.decide(320, None).end
    assert not turn.needs_judgement(352)  # two judgements per pause, no more


def test_an_unfinished_call_at_both_checks_waits_for_the_fallback() -> None:
    turn = two_checks([0.2, 0.3, 0.95])
    turn.add([b"\0\0" * 1600])
    turn.decide(160, turn.judge())
    turn.decide(256, turn.judge())
    assert not turn.decide(640, None).end
    assert turn.decide(1216, None).reason == "silence"
    assert not turn.needs_judgement(0)  # the user goes on: the next pause starts over
    assert turn.needs_judgement(160)


def test_the_judge_hears_at_most_the_last_8_seconds() -> None:
    calls: list[int] = []
    turn = taker(0.9, calls=calls)
    turn.start([])
    for _ in range(10):
        turn.add([bytes(16000 * 2)])  # 10 s
    turn.judge()
    assert calls == [turn_end.MAX_SAMPLES]


def test_own_turns_switch_off_googles_detector() -> None:
    setup = setup_message("m", None, with_work=False, own_turns=True)["setup"]
    assert setup["realtimeInputConfig"] == {"automaticActivityDetection": {"disabled": True}}
    assert "disabled" not in str(setup_message("m", None, with_work=False)["setup"])


def realtime(ws: FakeWs) -> list[str]:
    kinds = []
    for message in ws.sent:
        if "realtimeInput" not in message:  # a tool response
            continue
        (kind,) = message["realtimeInput"].keys()
        kinds.append(kind)
    return kinds


async def run(
    probability: float,
    scores: list[float],
    heard: list[int] | None = None,
    *,
    page: Page | None = None,
    dot: str = "",
) -> tuple[list[str], FakeWs]:
    """Feeds one 32 ms window per score; the judge answers ``probability``. ``dot``:
    "speaking" (Google still sends the answer) or "playing" (the page plays its end)."""
    feed = iter(scores)
    gate = SpeechGate(lambda _: next(feed))
    page = page or Page()

    def judge(samples: np.ndarray) -> float:
        if heard is not None:
            heard.append(len(samples))
        return probability

    conversation = GeminiLiveConversation(
        page.send_bytes, page.send_text, speech_gate=gate, turn_judge=judge
    )
    ws = FakeWs()
    conversation._ws = ws
    conversation._speaking = dot == "speaking"
    for index in range(len(scores)):
        if dot == "playing":
            conversation.note_played({"busy": True})
        await conversation.feed_mic(window(index))
    return realtime(ws), ws


def window(index: int) -> bytes:
    """32 ms of samples that say which window they are."""
    return np.full(512, index + 1, dtype=np.int16).tobytes()


def first_audio_after(ws: FakeWs, starts: int) -> bytes:
    """The first audio Google got after the ``starts``-th activityStart (1-based)."""
    seen = 0
    for message in ws.sent:
        body = message["realtimeInput"]
        seen += "activityStart" in body
        if seen == starts and "audio" in body:
            return base64.b64decode(body["audio"]["data"])
    raise AssertionError("no audio after that activityStart")


def turn_messages(kinds: list[str]) -> list[str]:
    return [k for k in kinds if k != "audio"]


async def test_the_bridge_opens_a_turn_on_speech_and_closes_it_when_smart_turn_says_done() -> None:
    kinds, ws = await run(0.9, [0.1, 0.9, 0.9, 0.9, 0.9] + [0.9] * 3 + [0.1] * 11)
    assert kinds[0] == "activityStart"  # nothing reaches Google before the user speaks
    assert turn_messages(kinds) == ["activityStart", "activityEnd"]
    assert first_audio_after(ws, 1) == window(0)  # the onset kept from before the gate opened


async def test_going_on_after_a_pause_taken_for_the_end_opens_the_turn_again() -> None:
    # "Türkiye'nin başkenti neresidir, [pause] biliyor musun?": the first half sounds complete
    kinds, ws = await run(0.9, [0.9] * 6 + [0.1] * 11 + [0.9] * 4 + [0.1] * 11)
    assert turn_messages(kinds) == [
        "activityStart",
        "activityEnd",
        "activityStart",  # the rest of the sentence reaches Google (it may answer twice)
        "activityEnd",
    ]
    # the rest of the sentence reaches Google from its first voiced window, not the 4th
    # (voice is back at window 17; the gate's rule is met at window 20; the turn ended at the
    # early check, so the held windows reach back to the quiet just before the voice)
    assert first_audio_after(ws, 2) in [window(i) for i in range(13, 18)]


async def test_a_blip_after_the_hand_over_does_not_open_a_turn() -> None:
    # a "hı hı" clip leaking into the microphone, one window loud enough for speech
    kinds, _ = await run(0.9, [0.9] * 6 + [0.1] * 11 + [0.6] + [0.1] * 20)
    assert turn_messages(kinds) == ["activityStart", "activityEnd"]


async def test_a_long_pause_keeps_the_first_half_for_smart_turn() -> None:
    heard: list[int] = []
    # the pause outlasts the gate (it closes), then the user goes on within GOES_ON_S
    # a sure call (one judgement per pause), so heard[1] is the second pause's
    kinds, _ = await run(0.97, [0.9] * 6 + [0.1] * 20 + [0.9] * 6 + [0.1] * 11, heard)
    assert turn_messages(kinds) == ["activityStart", "activityEnd"] * 2
    assert heard[1] > heard[0]  # the second judgement hears the whole sentence


async def test_a_turn_long_after_the_hand_over_starts_afresh(monkeypatch: Any) -> None:
    monkeypatch.setattr(gemini_live, "GOES_ON_S", 0.0)
    heard: list[int] = []
    await run(0.97, [0.9] * 16 + [0.1] * 20 + [0.9] * 6 + [0.1] * 11, heard)  # a sure call
    assert heard[1] < heard[0]  # a new turn: the old sentence is not judged again


async def answered_then(scores: list[float], page: Page) -> tuple[list[str], FakeWs]:
    """A finished sentence is handed over, Dot starts to answer at once, then ``scores`` come
    in within GOES_ON_S of the hand-over (one 32 ms window each)."""
    first = [0.9] * 6 + [0.1] * 11
    feed = iter(first + scores)
    gate = SpeechGate(lambda _: next(feed))
    conversation = GeminiLiveConversation(
        page.send_bytes, page.send_text, speech_gate=gate, turn_judge=lambda _: 0.97
    )
    ws = FakeWs()
    conversation._ws = ws
    for index in range(len(first)):
        await conversation.feed_mic(window(index))
    conversation._speaking = True  # Google's answer is playing
    for index in range(len(first), len(first) + len(scores)):
        await conversation.feed_mic(window(index))
    return realtime(ws), ws


async def test_a_noise_as_dot_starts_answering_does_not_cut_the_answer() -> None:
    # 2026-12-07, Dot Next: a buzz ~0.6 s after the hand-over, while Dot already spoke, reopened
    # the turn at once and Google dropped every answer
    page = Page()
    kinds, _ = await answered_then([0.95] * 9 + [0.1] * 12, page)
    assert turn_messages(kinds) == ["activityStart", "activityEnd"]  # no second turn
    assert "resume:" in page.events
    assert "stop:" not in page.events


async def test_a_sentence_that_goes_on_under_dots_answer_reopens_the_same_turn() -> None:
    page = Page()
    windows = gemini_live.YIELD_CONFIRM_MS // 32 + 1
    kinds, _ = await answered_then([0.95] * (6 + windows) + [0.1] * 11, page)
    assert turn_messages(kinds) == ["activityStart", "activityEnd"] * 2
    assert "stop:" in page.events  # the early answer is dropped for the whole sentence


async def test_an_unfinished_sentence_keeps_the_turn_open() -> None:
    kinds, _ = await run(0.1, [0.9] * 6 + [0.1] * 20)  # ~640 ms of quiet
    assert turn_messages(kinds) == ["activityStart"]


async def test_an_unfinished_sentence_ends_after_the_fallback_silence() -> None:
    windows = turn_end.FALLBACK_MS // 32 + 1
    kinds, _ = await run(0.1, [0.9] * 6 + [0.1] * windows)
    assert turn_messages(kinds) == ["activityStart", "activityEnd"]


async def test_a_backchannel_under_dots_voice_never_reaches_google() -> None:
    # "hı hı" while Dot talks: ~300 ms of voice, then quiet. Google would drop the answer and
    # start a new one; instead Dot pauses on the page and goes on.
    page = Page()
    kinds, _ = await run(0.9, [0.95] * 9 + [0.1] * 12, page=page, dot="speaking")
    assert kinds == []
    assert "gate:" in page.events
    assert "resume:" in page.events
    assert "stop:" not in page.events


async def test_a_real_turn_under_dots_voice_reaches_google_whole() -> None:
    page = Page()
    windows = gemini_live.YIELD_CONFIRM_MS // 32 + 1
    kinds, ws = await run(0.9, [0.95] * (6 + windows) + [0.1] * 11, page=page, dot="speaking")
    assert turn_messages(kinds) == ["activityStart", "activityEnd"]
    assert first_audio_after(ws, 1) == window(0)  # from the first syllable, not from the decision
    assert "stop:" in page.events
    assert "resume:" not in page.events


async def test_google_is_told_how_much_of_the_cut_answer_was_heard() -> None:
    feed = iter([0.95] * (6 + gemini_live.YIELD_CONFIRM_MS // 32 + 1) + [0.1] * 11)
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes,
        page.send_text,
        speech_gate=SpeechGate(lambda _: next(feed)),
        turn_judge=lambda _: 0.9,
    )
    ws = FakeWs()
    conversation._ws = ws
    second = {
        "inlineData": {
            "mimeType": "audio/pcm;rate=24000",
            "data": base64.b64encode(bytes(48000)).decode(),
        }
    }  # 1 s of audio
    await conversation._handle(
        {
            "serverContent": {
                "modelTurn": {"parts": [second]},
                "outputTranscription": {"text": "Bak şimdi, "},
            }
        }
    )
    await conversation._handle(
        {
            "serverContent": {
                "modelTurn": {"parts": [second]},
                "outputTranscription": {"text": "İstanbul "},
            }
        }
    )
    await conversation._handle(
        {
            "serverContent": {
                "modelTurn": {"parts": [second]},
                "outputTranscription": {"text": "çok eski."},
            }
        }
    )
    conversation.note_played({"busy": True, "queuedMs": 1500})  # 1.5 of 3 s played
    for index in range(6 + gemini_live.YIELD_CONFIRM_MS // 32 + 1 + 11):
        await conversation.feed_mic(window(index))
    notes = [m["clientContent"] for m in ws.sent if "clientContent" in m]
    assert len(notes) == 1
    text = notes[0]["turns"][0]["parts"][0]["text"]
    assert "«Bak şimdi,»" in text
    assert notes[0]["turnComplete"] is False
    kinds = [next(iter(m)) for m in ws.sent]
    assert kinds.index("clientContent") == 1  # right after activityStart, before the audio


async def test_the_end_of_an_answer_still_playing_is_also_paused_not_cut() -> None:
    # Google has sent the whole answer; the page still plays it
    page = Page()
    kinds, _ = await run(0.9, [0.95] * 9 + [0.1] * 12, page=page, dot="playing")
    assert kinds == []
    assert "resume:" in page.events


async def test_talking_on_and_off_is_a_turn_after_the_longest_wait() -> None:
    page = Page()
    burst = [0.95] * 6 + [0.3] * 3  # voice, then a breath shorter than the dismissal
    kinds, _ = await run(0.9, burst * 10 + [0.1] * 12, page=page, dot="speaking")
    assert "activityStart" in kinds
    assert "stop:" in page.events


async def test_without_a_judge_google_ends_the_turns() -> None:
    feed = iter([0.9] * 6 + [0.1] * 12)
    gate = SpeechGate(lambda _: next(feed))
    page = Page()
    conversation = GeminiLiveConversation(page.send_bytes, page.send_text, speech_gate=gate)
    ws = FakeWs()
    conversation._ws = ws
    for _ in range(18):
        await conversation.feed_mic(b"\1\0" * 512)
    assert set(realtime(ws)) == {"audio"}


async def test_after_a_cut_over_the_end_of_an_answer_the_next_answer_is_heard() -> None:
    # Google had sent the whole answer (no `interrupted` will come): its next audio is new
    windows = 6 + gemini_live.YIELD_CONFIRM_MS // 32 + 1
    feed = iter([0.95] * windows)
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes,
        page.send_text,
        speech_gate=SpeechGate(lambda _: next(feed)),
        turn_judge=lambda _: 0.9,
    )
    conversation._ws = FakeWs()
    for index in range(windows):
        conversation.note_played({"busy": True})
        await conversation.feed_mic(window(index))
    assert "stop:" in page.events
    pcm = {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": "AAAA"}}
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [pcm]}}})
    assert page.audio == 3


async def test_going_on_right_after_the_hand_over_reopens_the_turn_at_once() -> None:
    # the user paused, Smart Turn handed over, Dot began: the user was not done (a voice held
    # past YIELD_CONFIRM_MS: a shorter sound there is weighed first, see the noise test above)
    voiced = 6 + gemini_live.YIELD_CONFIRM_MS // 32 + 1
    feed = iter([0.95] * voiced)
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes,
        page.send_text,
        speech_gate=SpeechGate(lambda _: next(feed)),
        turn_judge=lambda _: 0.9,
    )
    ws = FakeWs()
    conversation._ws = ws
    conversation._speaking = True
    conversation._handed_over_at = time.monotonic()
    for index in range(voiced):
        await conversation.feed_mic(window(index))
    assert "activityStart" in realtime(ws)
    assert "resume:" not in page.events
    assert "stop:" in page.events  # the early answer goes, on the page too
    # Google finishes that answer anyway: its rest is dropped, even after the user's words
    stale = {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": "AAAA"}}
    await conversation._handle({"serverContent": {"inputTranscription": {"text": "devamı"}}})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [stale]}}})
    await conversation._handle({"serverContent": {"turnComplete": True}})
    assert page.audio == 0
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [stale]}}})
    assert page.audio == 3  # the answer to the whole sentence


async def reopened_before_dot_was_heard() -> tuple[GeminiLiveConversation, Page, FakeWs]:
    """A sentence handed over at a pause, then the user going on before any answer came."""
    feed = iter([0.95] * 6 + [0.1] * 11 + [0.95] * 6 + [0.1] * 11)
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes,
        page.send_text,
        speech_gate=SpeechGate(lambda _: next(feed)),
        turn_judge=lambda _: 0.95,
    )
    ws = FakeWs()
    conversation._ws = ws
    for index in range(6 + 11 + 6):
        await conversation.feed_mic(window(index))
    assert turn_messages(realtime(ws)) == ["activityStart", "activityEnd", "activityStart"]
    return conversation, page, ws


async def end_the_turn(conversation: GeminiLiveConversation, ws: FakeWs) -> None:
    for index in range(11):
        await conversation.feed_mic(window(index))
    assert turn_messages(realtime(ws))[-1] == "activityEnd"


PCM = {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": "AAAA"}}


async def test_an_answer_to_half_the_sentence_never_plays_under_the_users_voice() -> None:
    conversation, page, ws = await reopened_before_dot_was_heard()
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 0  # held while the user talks
    await end_the_turn(conversation, ws)
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 0  # the rest of that answer goes too...
    await conversation._handle({"serverContent": {"turnComplete": True}})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3  # ...and the answer to the whole sentence plays


async def test_a_half_answer_that_ended_while_held_leaves_the_next_answer_alone() -> None:
    conversation, page, ws = await reopened_before_dot_was_heard()
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    await conversation._handle({"serverContent": {"turnComplete": True}})
    await end_the_turn(conversation, ws)
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3


async def test_a_line_dot_ignored_without_a_turn_complete_does_not_join_the_next() -> None:
    # "Oğlum, ..." got no answer and Google closed nothing; then a line for Dot
    feed = iter([0.95] * 6 + [0.1] * 11)
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes,
        page.send_text,
        speech_gate=SpeechGate(lambda _: next(feed)),
        turn_judge=lambda _: 0.95,
    )
    conversation._ws = FakeWs()
    words = {"inputTranscription": {"text": "Oğlum, ayakkabını giy."}}
    await conversation._handle({"serverContent": words})
    for index in range(6 + 11):  # the next line opens a new turn of its own
        await conversation.feed_mic(window(index))
    asked = {"inputTranscription": {"text": "Bana bir liste önerir misin?"}}
    await conversation._handle({"serverContent": asked})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3  # answered: the old line's "Oğlum" is not read into this one


async def test_with_no_half_answer_the_answer_plays_at_once() -> None:
    conversation, page, ws = await reopened_before_dot_was_heard()
    await end_the_turn(conversation, ws)
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3


async def test_googles_interruption_in_the_hold_leaves_the_whole_answer_audible() -> None:
    conversation, page, ws = await reopened_before_dot_was_heard()
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    await conversation._handle({"serverContent": {"interrupted": True}})  # Google dropped it
    await end_the_turn(conversation, ws)
    # no words of the user's were transcribed in between to lift the mute
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3


async def test_a_half_answer_closed_by_generation_complete_lets_the_whole_answer_play() -> None:
    conversation, page, ws = await reopened_before_dot_was_heard()
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    await end_the_turn(conversation, ws)
    await conversation._handle({"serverContent": {"generationComplete": True}})  # no turnComplete
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3


async def test_a_work_call_on_half_a_sentence_starts_no_work() -> None:
    asked: list[str] = []

    async def ask_dot(request: str, on_status: Any = None) -> str:
        asked.append(request)
        return "tamam"

    conversation, page, ws = await reopened_before_dot_was_heard()
    conversation._work = ask_dot
    early = {"id": "h1", "name": "ask_dot", "args": {"request": "takvimime bak"}}
    await conversation._handle({"toolCall": {"functionCalls": [early]}})
    sent = [m["toolResponse"]["functionResponses"][0] for m in ws.sent if "toolResponse" in m]
    (response,) = sent
    assert response["scheduling"] == "SILENT"
    assert response["response"]["result"] == voice_tr.COPY.work_too_soon
    assert conversation._tasks == set()  # no work started on half a request
    await end_the_turn(conversation, ws)
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 0  # that answer's audio goes with it
    await conversation._handle({"serverContent": {"turnComplete": True}})
    whole = {"id": "h2", "name": "ask_dot", "args": {"request": "takvimime bak, yarın için"}}
    await conversation._handle({"toolCall": {"functionCalls": [whole]}})
    await asyncio.gather(*conversation._tasks)
    assert asked == ["takvimime bak, yarın için"]


async def test_the_whole_sentences_work_call_ends_a_half_answer_google_never_closed() -> None:
    release = asyncio.Event()

    async def ask_dot(request: str, on_status: Any = None) -> str:
        await release.wait()
        return "tamam"

    conversation, page, ws = await reopened_before_dot_was_heard()
    conversation._work = ask_dot
    early = {"id": "h1", "name": "ask_dot", "args": {"request": "takvimime bak"}}
    await conversation._handle({"toolCall": {"functionCalls": [early]}})
    await end_the_turn(conversation, ws)
    # no audio and no turnComplete for the half answer: the whole sentence's call comes next
    whole = {"id": "h2", "name": "ask_dot", "args": {"request": "takvimime bak, yarın için"}}
    await conversation._handle({"toolCall": {"functionCalls": [whole]}})
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [PCM]}}})
    assert page.audio == 3  # its "bakıyorum" is heard
    release.set()
    await asyncio.gather(*conversation._tasks)


async def test_sustained_overlap_yields_within_half_a_second() -> None:
    page = Page()
    kinds, ws = await run(0.9, [0.96] * 15, page=page, dot="speaking")
    assert turn_messages(kinds) == ["activityStart"]
    assert first_audio_after(ws, 1) == window(0)
    assert "stop:" in page.events


async def test_quiet_after_a_short_interjection_does_not_confirm_a_turn() -> None:
    page = Page()
    kinds, _ = await run(0.9, [0.96] * 13 + [0.1] * 12, page=page, dot="speaking")
    assert kinds == []
    assert "resume:" in page.events
