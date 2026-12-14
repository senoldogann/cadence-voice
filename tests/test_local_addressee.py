"""The addressee judge without the network: prefilter, request, verdicts, and the bridge's drop."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from cadence.local import addressee, gemini_live
from cadence.local.addressee import GeminiAddresseeJudge, Verdict, opener
from cadence.local.gemini_live import GeminiLiveConversation
from cadence.locales import voice_en, voice_tr

NAME_CALL = "Emir, gel bak, sen de makarna ister misin?"


# --- the prefilter ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "word"),
    [
        (" Emir, gel bak, sen de makarna ister misin?", "Emir"),
        ("Anladım, peki bunu nasıl yaparım?", "Anladım"),  # passes: the judge decides
        ("İstanbul, yarın kaç derece?", "İstanbul"),
        ("emma , come here", "emma"),  # no capital needed
        ("Dot, bana bir fıkra anlat.", None),  # the assistant's name
        ("Bat, bana bir fıkra anlat.", None),  # Gemini's "Dot" misheard
        ("DOT, bak.", None),
        ("Bugün hava nasıl?", None),  # no comma after the first word
        ("Peki bunu nasıl yaparım, söyler misin?", None),
        ("2024, ne yıldı?", None),  # a number is no word
        ("", None),
    ],
)
def test_the_prefilter_takes_one_word_and_a_comma_not_the_assistant(
    line: str, word: str | None
) -> None:
    assert opener(line, ("dot",), "tr") == word


def test_sound_alikes_keep_the_consonant_shape() -> None:
    assert addressee.sounds_like("bat", "dot")
    assert addressee.sounds_like("dut", "dot")
    assert not addressee.sounds_like("emir", "dot")
    assert not addressee.sounds_like("dotty", "dot")


def test_words_after_the_opener() -> None:
    assert addressee.words_after_opener("Emir,") == 0
    assert addressee.words_after_opener("Emir, gel bak") == 2


# --- the request and the reply -----------------------------------------------------------


PROMPT_COPY = replace(voice_en.COPY, addressee_prompt="PROMPT")


def test_the_request_holds_the_prompt_the_turn_and_a_two_value_schema() -> None:
    body = addressee.judge_request("PROMPT", "TURN")
    assert body["systemInstruction"]["parts"][0]["text"] == "PROMPT"
    assert body["contents"][0]["parts"][0]["text"] == "TURN"
    config = body["generationConfig"]
    assert config["responseSchema"]["properties"]["to"]["enum"] == ["assistant", "other"]
    assert config["thinkingConfig"] == {"thinkingLevel": "minimal"}


def test_the_judges_turn_is_the_copys_frame_with_the_lines() -> None:
    copy = replace(
        voice_tr.COPY,
        addressee_frame="Önce:\n{context}\nYeni: «{line}»",
        addressee_no_context="(yok)",
        addressee_labels=("kullanıcı", "asistan"),
    )
    turn = copy.judge_turn([("user", "Merhaba."), ("assistant", "Buyrun.")], f" {NAME_CALL} ")
    assert turn == f"Önce:\nkullanıcı: Merhaba.\nasistan: Buyrun.\nYeni: «{NAME_CALL}»"
    assert copy.judge_turn([], "x") == "Önce:\n(yok)\nYeni: «x»"
    for shipped in (voice_tr.COPY, voice_en.COPY):  # the shipped frame, from the copy
        assert "(nothing yet)" in shipped.judge_turn([], "x")
    with pytest.raises(ValueError, match="addressee_frame"):
        replace(voice_en.COPY, addressee_frame="no line here: {context}")


def test_the_judge_prompt_names_the_configured_assistant() -> None:
    assert '"Dot"' in voice_tr.COPY.judge_prompt
    assert "{name}" not in voice_tr.COPY.judge_prompt
    renamed = replace(voice_tr.COPY, listening=replace(voice_tr.LISTENING, names=("irem",)))
    assert '"İrem"' in renamed.judge_prompt  # capitalised the Turkish way
    assert "Dot" not in renamed.judge_prompt
    unnamed = replace(voice_tr.COPY, listening=replace(voice_tr.LISTENING, names=()))
    assert "named the assistant" in unnamed.judge_prompt


def reply(text: str) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


@pytest.mark.parametrize(
    ("body", "verdict"),
    [
        (reply('{"to": "other"}'), "other"),
        (reply('{"to": "assistant"}'), "assistant"),
        (reply('{"to": "someone"}'), None),
        (reply("not json"), None),
        (reply("[1]"), None),
        ({"candidates": []}, None),
        ({}, None),
    ],
)
def test_a_verdict_is_read_or_none(body: dict[str, Any], verdict: str | None) -> None:
    assert addressee.parse_verdict(body) == verdict


def test_every_shipped_copy_has_a_judge_prompt() -> None:
    for copy in (voice_tr.COPY, voice_en.COPY):
        assert '{"to": "other"}' in copy.addressee_prompt
        assert "unsure" in copy.addressee_prompt


def test_the_judge_is_made_only_with_a_prompt_and_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    no_prompt = replace(voice_en.COPY, addressee_prompt="")
    assert addressee.make_judge(PROMPT_COPY) is None  # no key
    assert addressee.make_judge(no_prompt, "key") is None  # the copy has no prompt
    assert isinstance(addressee.make_judge(PROMPT_COPY, "key"), GeminiAddresseeJudge)
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    assert addressee.make_judge(PROMPT_COPY) is not None


def test_the_judge_flag_is_off_unless_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CADENCE_ADDRESSEE_JUDGE", raising=False)
    assert not addressee.enabled()  # opt-in: unset is off
    for flag in ("off", "0", "no", "False", "", "maybe"):
        monkeypatch.setenv("CADENCE_ADDRESSEE_JUDGE", flag)
        assert not addressee.enabled(), flag
    for flag in ("on", "1", "yes", "True", " ON "):
        monkeypatch.setenv("CADENCE_ADDRESSEE_JUDGE", flag)
        assert addressee.enabled(), flag


# --- the judge over HTTP (a local fake of Google's endpoint) ------------------------------


async def judge_against(
    monkeypatch: pytest.MonkeyPatch, handler: Any, *, timeout_s: float = 2.0
) -> tuple[GeminiAddresseeJudge, TestServer, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []

    async def endpoint(request: web.Request) -> web.StreamResponse:
        seen.append({"key": request.headers.get("x-goog-api-key"), "body": await request.json()})
        result: web.StreamResponse = await handler(request)
        return result

    app = web.Application()
    app.router.add_post("/v1beta/models/{model}", endpoint)
    server = TestServer(app)
    await server.start_server()
    base = str(server.make_url("/v1beta/models/"))  # (make_url would escape the braces)
    monkeypatch.setattr(addressee, "JUDGE_URL", base + "{model}:generateContent")
    return GeminiAddresseeJudge(PROMPT_COPY, "test-key", timeout_s=timeout_s), server, seen


async def test_the_judge_posts_with_the_key_in_a_header(monkeypatch: pytest.MonkeyPatch) -> None:
    async def other(_: web.Request) -> web.Response:
        return web.json_response(reply('{"to": "other"}'))

    judge, server, seen = await judge_against(monkeypatch, other)
    context = [("user", f"line {n}") for n in range(5)] + [("assistant", "Buyrun.")]
    try:
        verdict = await judge.judge(context, NAME_CALL)
    finally:
        await judge.aclose()
        await judge.aclose()  # twice is harmless
        await server.close()
    assert verdict.to == "other"
    assert verdict.reason == "ok"
    assert verdict.ms >= 0
    assert seen[0]["key"] == "test-key"
    assert "test-key" not in json.dumps(seen[0]["body"])
    assert judge.calls == 1
    body = seen[0]["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "PROMPT"
    text = body["contents"][0]["parts"][0]["text"]  # the last CONTEXT_LINES lines only
    assert "line 1" not in text
    assert "line 2" in text
    assert "assistant: Buyrun." in text
    assert NAME_CALL in text


@pytest.mark.parametrize(
    ("status", "reason"), [(429, "rate_limited"), (500, "http_500"), (200, "unreadable")]
)
async def test_no_verdict_on_a_refusal_or_an_unreadable_reply(
    monkeypatch: pytest.MonkeyPatch, status: int, reason: str
) -> None:
    async def refuse(_: web.Request) -> web.Response:
        return web.json_response({"error": "x"}, status=status)

    judge, server, seen = await judge_against(monkeypatch, refuse)
    try:
        first = await judge.judge([], NAME_CALL)
        second = await judge.judge([], NAME_CALL)
    finally:
        await judge.aclose()
        await server.close()
    assert first.to is None
    assert first.reason == reason
    if status == 429:  # it rests instead of asking again into the quota
        assert second.reason == "resting"
        assert len(seen) == 1
        assert judge.rate_limited == 1
    else:
        assert len(seen) == 2


async def test_a_late_reply_is_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow(_: web.Request) -> web.Response:
        await asyncio.sleep(1.0)
        return web.json_response(reply('{"to": "other"}'))

    judge, server, _ = await judge_against(monkeypatch, slow, timeout_s=0.05)
    try:
        verdict = await judge.judge([], NAME_CALL)
    finally:
        await judge.aclose()
        await server.close()
    assert verdict.to is None
    assert verdict.reason == "timeout"


async def test_a_connection_error_is_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(addressee, "JUDGE_URL", "http://127.0.0.1:9/{model}")  # nothing listens
    judge = GeminiAddresseeJudge(PROMPT_COPY, "test-key", timeout_s=1.0)
    try:
        verdict = await judge.judge([], NAME_CALL)
    finally:
        await judge.aclose()
    assert verdict.to is None
    assert verdict.reason not in ("ok", "timeout")


async def test_waiting_briefly_gives_a_verdict_only_in_time() -> None:
    async def after(delay: float, verdict: Verdict) -> Verdict:
        await asyncio.sleep(delay)
        return verdict

    async def fails() -> Verdict:
        raise RuntimeError("boom")

    fast = asyncio.create_task(after(0, Verdict("other", 1)))
    assert await addressee.wait_briefly(fast, 0.5) == Verdict("other", 1)
    slow = asyncio.create_task(after(5, Verdict("other", 1)))
    assert await addressee.wait_briefly(slow, 0.01) is None
    slow.cancel()
    await asyncio.sleep(0)
    assert await addressee.wait_briefly(slow, 0.01) is None  # cancelled
    broken = asyncio.create_task(fails())
    assert await addressee.wait_briefly(broken, 0.5) is None


# --- the bridge -----------------------------------------------------------------------------


class FakeJudge:
    """Answers ``to`` after ``delay_s``, or raises."""

    def __init__(self, to: str | None, delay_s: float = 0.0, error: bool = False) -> None:
        self.to, self.delay_s, self.error = to, delay_s, error
        self.asked: list[tuple[list[tuple[str, str]], str]] = []

    async def judge(self, context: Sequence[tuple[str, str]], line: str) -> Verdict:
        self.asked.append((list(context), line))
        await asyncio.sleep(self.delay_s)
        if self.error:
            raise RuntimeError("no network in tests")
        return Verdict(self.to, self.delay_s * 1000)  # type: ignore[arg-type]

    async def aclose(self) -> None:
        return None


class FakeWs:
    closed = False

    async def send_str(self, _: str) -> None:
        return None


class Page:
    def __init__(self) -> None:
        self.audio = 0

    async def send_bytes(self, pcm: bytes) -> None:
        self.audio += len(pcm)

    async def send_text(self, _: str) -> None:
        return None


def audio() -> dict[str, Any]:
    from base64 import b64encode

    return {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": b64encode(b"\0" * 480)}}


def with_judge(judge: Any, copy: Any = voice_tr.COPY) -> tuple[GeminiLiveConversation, Page]:
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes, page.send_text, copy=copy, addressee_judge=judge
    )
    conversation._ws = FakeWs()
    return conversation, page


async def say(conversation: GeminiLiveConversation, text: str) -> None:
    await conversation._handle({"serverContent": {"inputTranscription": {"text": text}}})


async def answer(conversation: GeminiLiveConversation) -> None:
    await conversation._handle({"serverContent": {"modelTurn": {"parts": [audio()]}}})


async def test_a_line_the_judge_finds_for_someone_else_gets_no_answer(quick_settle: float) -> None:
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    await say(conversation, NAME_CALL)
    await asyncio.sleep(quick_settle)  # the line stands still: asked
    await answer(conversation)
    assert page.audio == 0
    assert judge.asked == [([], NAME_CALL)]
    await conversation._handle({"serverContent": {"turnComplete": True}})
    await say(conversation, "Bugün hava nasıl?")  # no opener: no call, answered
    await answer(conversation)
    assert page.audio > 0
    assert len(judge.asked) == 1
    await conversation.aclose()


async def test_a_line_the_judge_finds_for_the_assistant_is_answered() -> None:
    judge = FakeJudge("assistant")
    conversation, page = with_judge(judge)
    await say(conversation, "Anladım, peki bunu nasıl yaparım?")
    await answer(conversation)
    assert page.audio > 0
    await conversation.aclose()


@pytest.mark.parametrize(
    "judge", [FakeJudge("other", delay_s=1.0), FakeJudge(None), FakeJudge("other", error=True)]
)
async def test_a_late_failed_or_empty_verdict_never_drops(
    judge: FakeJudge, quick_settle: float
) -> None:
    conversation, page = with_judge(judge)
    await say(conversation, NAME_CALL)
    await asyncio.sleep(quick_settle)  # the line stands still: asked
    assert conversation._judgement is not None
    loop = asyncio.get_running_loop()
    began = loop.time()
    await answer(conversation)
    held = loop.time() - began
    assert page.audio > 0
    assert held < gemini_live.JUDGE_HOLD_MS / 1000 + 0.1  # the first audio waited 150 ms at most
    await conversation.aclose()  # the late verdict is cancelled, not left behind
    assert not conversation._judging


async def test_a_verdict_given_before_the_first_audio_is_waited_for_briefly(
    quick_settle: float,
) -> None:
    judge = FakeJudge("other", delay_s=0.1)  # asked when the line stood still, in within the hold
    conversation, page = with_judge(judge)
    await say(conversation, NAME_CALL)
    await asyncio.sleep(quick_settle)
    assert len(judge.asked) == 1
    await answer(conversation)
    assert page.audio == 0
    await conversation.aclose()


@pytest.fixture
def quick_settle(monkeypatch: pytest.MonkeyPatch) -> float:
    """Google's turn-taking waits JUDGE_SETTLE_MS for the line to stand still: 20 ms here."""
    monkeypatch.setattr(gemini_live, "JUDGE_SETTLE_MS", 20)
    return 0.06  # a pause long enough for it


async def test_googles_turn_taking_asks_once_the_line_stands_still() -> None:
    # the transcript comes in pieces a few ms apart: one request after a JUDGE_SETTLE_MS pause,
    # not one per piece (the free tier rests the judge 60 s after a 429)
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)  # Google's turn-taking: no hand-over is seen
    for piece in [" Emir,", " gel", " bak,", " sen", " de", " makarna", " ister", " misin?"]:
        await say(conversation, piece)
        await asyncio.sleep(0.01)
    assert judge.asked == []  # the line is still growing
    await asyncio.sleep(gemini_live.JUDGE_SETTLE_MS / 1000 + 0.1)
    assert [line for _, line in judge.asked] == [NAME_CALL]  # once, on the whole line
    await answer(conversation)
    assert page.audio == 0
    await conversation.aclose()


async def test_googles_turn_taking_neither_asks_nor_holds_at_the_first_audio() -> None:
    # a judge as slow as measured (0.6 s): a request sent at the first audio could never be in
    # time, so none is sent and the audio is not held for it
    judge = FakeJudge("other", delay_s=0.6)
    conversation, page = with_judge(judge)
    for piece in [" Emir,", " gel bak, sen de", " makarna", " ister", " misin?"]:
        await say(conversation, piece)
    await asyncio.sleep(0)
    assert judge.asked == []
    loop = asyncio.get_running_loop()
    began = loop.time()
    await answer(conversation)  # Google's hand-over, before the line stood still
    held = loop.time() - began
    assert judge.asked == []
    assert held < 0.05
    assert page.audio > 0  # answered, as with no judge
    await asyncio.sleep(gemini_live.JUDGE_SETTLE_MS / 1000 + 0.1)
    assert judge.asked == []  # the wait was called off, no request after it either
    await conversation.aclose()


async def test_a_short_name_call_is_judged_with_googles_turn_taking(quick_settle: float) -> None:
    # "Emir, gel bak": two words after the opener, under JUDGE_AFTER_WORDS; the pause stands in
    # for the hand-over Google never shows
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    for piece in [" Emir,", " gel bak"]:
        await say(conversation, piece)
    await asyncio.sleep(quick_settle)
    assert [line for _, line in judge.asked] == ["Emir, gel bak"]
    await answer(conversation)
    assert page.audio == 0
    await conversation.aclose()


async def test_a_verdict_on_part_of_the_line_never_drops_the_answer(quick_settle: float) -> None:
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    for piece in [" Emir,", " gel bak,", " sen de", " makarna ister misin?"]:
        await say(conversation, piece)  # each pause asks again, JUDGE_ASKS_MAX times at most
        await asyncio.sleep(quick_settle)
    assert [line for _, line in judge.asked] == ["Emir,", "Emir, gel bak,", "Emir, gel bak, sen de"]
    await answer(conversation)  # the last piece came after the last request
    assert page.audio > 0
    await conversation.aclose()


class NamesDot(FakeJudge):
    """ "assistant" when the line holds "Dot", "other" otherwise."""

    async def judge(self, context: Sequence[tuple[str, str]], line: str) -> Verdict:
        self.asked.append((list(context), line))
        return Verdict("assistant" if "Dot" in line else "other", 1.0)


@pytest.mark.parametrize("own_turns", [False, True])
async def test_a_line_that_names_the_assistant_later_is_answered(
    own_turns: bool, quick_settle: float
) -> None:
    # "Emir, bir saniye bekle. Dot, saat kaç?": the first words alone read as for Emir
    judge = FakeJudge("other")  # whatever the judge says
    conversation, page = with_judge(judge)
    conversation._own_turns = own_turns
    conversation._turn_open = own_turns  # with Smart Turn: the user is still talking
    for piece in [" Emir,", " bir saniye", " bekle."]:
        await say(conversation, piece)
    await asyncio.sleep(quick_settle)  # Google's turn-taking: a pause, so it is asked
    conversation._turn_open = False  # handed over; the rest of the transcript comes after
    for piece in [" Dot,", " saat kaç?"]:
        await say(conversation, piece)
    await asyncio.sleep(0.01)
    await answer(conversation)
    assert page.audio > 0
    assert [line for _, line in judge.asked] == ["Emir, bir saniye bekle."]  # not asked again
    await conversation.aclose()


async def test_a_sound_alike_of_the_name_later_in_the_line_is_answered() -> None:
    judge = NamesDot(None)
    conversation, page = with_judge(judge)
    conversation._own_turns = conversation._turn_open = True
    for piece in [" Emir,", " bir saniye", " bekle."]:
        await say(conversation, piece)
    await say(conversation, " Bat, saat kaç?")  # still talking: no new request yet
    await asyncio.sleep(0)
    assert [line for _, line in judge.asked] == ["Emir, bir saniye bekle."]
    conversation._turn_open = False
    conversation._maybe_judge(handed_over=True)  # what the hand-over in feed_mic calls
    await asyncio.sleep(0.01)
    # "Bat," at a sentence's start is "Dot" misheard: never dropped, and not asked about
    assert [line for _, line in judge.asked] == ["Emir, bir saniye bekle."]
    await answer(conversation)
    assert page.audio > 0
    await conversation.aclose()


async def test_the_whole_line_is_judged_again_at_the_hand_over() -> None:
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    conversation._own_turns = conversation._turn_open = True
    for piece in [" Emir,", " gel bak, sen de", " makarna ister misin?"]:
        await say(conversation, piece)
        await asyncio.sleep(0)
    assert [line for _, line in judge.asked] == ["Emir, gel bak, sen de"]
    conversation._turn_open = False
    conversation._maybe_judge(handed_over=True)
    await asyncio.sleep(0.01)
    assert [line for _, line in judge.asked] == ["Emir, gel bak, sen de", NAME_CALL]
    await answer(conversation)
    assert page.audio == 0  # the verdict on the whole line
    await conversation.aclose()


@pytest.mark.parametrize(
    ("line", "named"),
    [
        ("Emir, bir saniye bekle. Dot, saat kaç?", True),
        ("Emir, bekle, dot saat kaç?", True),  # the name itself, anywhere
        ("Emir, bir saniye bekle. Bat, saat kaç?", True),  # a sound-alike where a call stands
        (NAME_CALL, False),  # "bak" has the shape of "dot", but no call stands there
        ("Emir, gel buraya gibi bir şey.", False),
        ("Emir, gel. DOT, bak.", True),
    ],
)
def test_a_line_names_the_assistant(line: str, named: bool) -> None:
    assert addressee.names_assistant(line, ("dot",), "tr") is named


async def done(conversation: GeminiLiveConversation) -> None:
    await conversation._handle({"serverContent": {"turnComplete": True}})


@pytest.mark.parametrize("own_turns", [False, True])
async def test_a_late_transcript_while_dot_answers_never_mutes_the_next_line(
    own_turns: bool,
) -> None:
    # Google sends the transcript of a line after Dot began answering it
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    conversation._own_turns = own_turns  # True: Smart Turn's mode, the turn handed over
    await answer(conversation)  # the answer to "Emir, gel bak, ..." begins
    await say(conversation, NAME_CALL)  # its transcript, late
    await asyncio.sleep(0.01)
    assert judge.asked == []  # that line is answered already: nothing to judge
    await done(conversation)
    before = page.audio
    await say(conversation, "Saat kaç?")  # the next line, for Dot
    await answer(conversation)
    assert page.audio > before
    assert conversation._history[0] == ("user", NAME_CALL)  # the late words closed their line
    await conversation.aclose()


@pytest.mark.parametrize("turn_complete_after", [False, True])
async def test_cutting_in_with_googles_turn_taking_closes_the_old_line(
    turn_complete_after: bool,
) -> None:
    # Google's turn-taking (no Smart Turn): Dot answers, the late transcript of the answered line
    # comes in, the user cuts in (Google sends `interrupted`, maybe a turnComplete after it),
    # then says a line for Dot
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    await answer(conversation)
    await say(conversation, NAME_CALL)  # late, while Dot speaks
    await conversation._handle({"serverContent": {"interrupted": True}})
    assert conversation._heard == []  # the old line is closed
    assert conversation._history[-1] == ("user", NAME_CALL)
    if turn_complete_after:
        await done(conversation)
    before = page.audio
    await say(conversation, " Saat kaç?")
    await asyncio.sleep(0.01)
    await answer(conversation)
    assert page.audio > before  # "Saat kaç?" is answered
    assert judge.asked == []  # no opener once the old words are gone: nothing to judge
    assert conversation._history[-1] == ("user", "Saat kaç?")
    await conversation.aclose()


async def test_a_verdict_is_forgotten_when_the_answer_ends() -> None:
    judge = FakeJudge("other", delay_s=1.0)
    conversation, _ = with_judge(judge)
    await say(conversation, NAME_CALL)
    await answer(conversation)  # late verdict: answered
    assert conversation._speaking
    conversation._judgement = asyncio.ensure_future(asyncio.sleep(0, Verdict("other", 1)))
    await done(conversation)
    assert conversation._judgement is None
    await conversation.aclose()


async def test_cutting_in_on_dot_closes_the_old_line_and_its_verdict() -> None:
    # Smart Turn's mode: Dot answers, the late transcript of the old line comes in, then the user
    # takes the floor with a line for Dot
    from cadence.local.speech_gate import SpeechGate
    from test_local_turn_end import window

    windows = 6 + gemini_live.YIELD_CONFIRM_MS // 32 + 1
    feed = iter([0.95] * windows + [0.1] * 11)
    judge = FakeJudge("other")
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes,
        page.send_text,
        speech_gate=SpeechGate(lambda _: next(feed)),
        turn_judge=lambda _: 0.95,
        addressee_judge=judge,
    )
    conversation._ws = FakeWs()
    await answer(conversation)
    await say(conversation, NAME_CALL)  # late, while Dot speaks
    for index in range(windows):  # the user takes the floor
        await conversation.feed_mic(window(index))
    assert conversation._turn_open
    assert conversation._heard == []  # the old line is closed
    await say(conversation, " Saat kaç, biliyor musun?")
    for index in range(11):  # Smart Turn: done
        await conversation.feed_mic(window(index))
    assert not conversation._turn_open
    before = page.audio
    await answer(conversation)
    assert page.audio > before
    assert judge.asked == []
    await conversation.aclose()


async def test_a_handed_over_turn_is_judged_with_what_is_in() -> None:
    judge = FakeJudge("other")
    conversation, _ = with_judge(judge)
    conversation._own_turns = True
    await say(conversation, "Emir, gel")  # the turn is not open: it was handed over
    await asyncio.sleep(0)
    assert [line for _, line in judge.asked] == ["Emir, gel"]
    await conversation.aclose()


async def test_a_line_that_asked_for_work_is_never_dropped_by_the_judge() -> None:
    release = asyncio.Event()

    async def work(_: str, on_status: Any = None) -> str:
        await release.wait()
        return "done"

    judge = FakeJudge("other")
    page = Page()
    conversation = GeminiLiveConversation(
        page.send_bytes, page.send_text, work=work, addressee_judge=judge
    )
    conversation._ws = FakeWs()
    await say(conversation, "Deniz, yarınki toplantıyı takvimime ekler misin?")
    call = {"toolCall": {"functionCalls": [{"id": "t1", "args": {"request": "takvim"}}]}}
    await conversation._handle(call)
    await answer(conversation)
    assert page.audio > 0
    release.set()
    await asyncio.gather(*conversation._tasks)
    await conversation.aclose()


async def test_the_judge_sees_the_last_lines_of_the_conversation(quick_settle: float) -> None:
    judge = FakeJudge("assistant")
    conversation, _ = with_judge(judge)
    await say(conversation, "Merhaba Dot.")
    await answer(conversation)
    await conversation._handle(
        {"serverContent": {"outputTranscription": {"text": "Merhaba!"}, "turnComplete": True}}
    )
    await say(conversation, NAME_CALL)
    await asyncio.sleep(quick_settle)
    context, _ = judge.asked[0]
    assert context == [("user", "Merhaba Dot."), ("assistant", "Merhaba!")]
    await conversation.aclose()


async def test_the_assistant_named_first_is_never_judged() -> None:
    judge = FakeJudge("other")
    conversation, page = with_judge(judge, voice_tr.COPY)
    await say(conversation, "Dot, bana kısa bir fıkra anlatır mısın?")
    await answer(conversation)
    assert page.audio > 0
    assert judge.asked == []
    await conversation.aclose()


async def test_no_judge_uses_room_cues_and_keeps_ambiguous_openers() -> None:
    conversation, page = with_judge(None)
    await say(conversation, NAME_CALL)
    await answer(conversation)
    assert page.audio == 0
    await done(conversation)
    await say(conversation, "Anladım, peki bunu nasıl yaparım?")
    await answer(conversation)
    assert page.audio > 0
    await conversation.aclose()


async def test_a_lost_session_forgets_the_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = FakeJudge("other")
    conversation, _page = with_judge(judge)
    await say(conversation, NAME_CALL)
    conversation._closed = True  # no reconnect
    await conversation._lost()
    assert conversation._judgement is None
    await conversation.aclose()


async def test_the_bench_bare_arm_answers_a_name_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from cadence.bench.baseline import BareGeminiLive

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")  # a key is set, still no judge there
    page = Page()
    bare = BareGeminiLive(page.send_bytes, page.send_text, copy=voice_tr.COPY)
    bare._ws = FakeWs()
    assert bare._addressee is None
    await say(bare, NAME_CALL)
    await answer(bare)
    assert page.audio > 0


async def test_the_voice_agent_has_no_judge_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from cadence.voice import VoiceAgent

    monkeypatch.delenv("CADENCE_ADDRESSEE_JUDGE", raising=False)
    page = Page()
    default = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False)
    assert default.addressee_judge is None  # None: the environment decides, and unset is off
    assert default.conversation(page.send_bytes, page.send_text)._addressee is None
    await default.aclose()
    monkeypatch.setenv("CADENCE_ADDRESSEE_JUDGE", "off")
    off = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False, addressee_judge=False)
    assert off.conversation(page.send_bytes, page.send_text)._addressee is None
    await off.aclose()


async def test_the_voice_agent_makes_one_judge_when_turned_on_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cadence.voice import VoiceAgent

    monkeypatch.delenv("CADENCE_ADDRESSEE_JUDGE", raising=False)
    agent = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False, addressee_judge=True)
    page = Page()
    first = agent.conversation(page.send_bytes, page.send_text)
    second = agent.conversation(page.send_bytes, page.send_text)
    assert isinstance(first._addressee, GeminiAddresseeJudge)
    assert first._addressee is second._addressee
    await agent.aclose()
    monkeypatch.setenv("CADENCE_ADDRESSEE_JUDGE", "on")  # the environment turns it on too
    by_env = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False)
    assert by_env.conversation(page.send_bytes, page.send_text)._addressee is not None
    await by_env.aclose()


@pytest.mark.parametrize(
    ("env", "choice", "judged"),
    [("on", False, False), ("on", None, True), ("off", True, True), ("off", None, False)],
)
async def test_an_explicit_addressee_judge_choice_wins_over_the_environment(
    monkeypatch: pytest.MonkeyPatch, env: str, choice: bool | None, judged: bool
) -> None:
    from cadence.voice import VoiceAgent

    monkeypatch.setenv("CADENCE_ADDRESSEE_JUDGE", env)
    agent = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False, addressee_judge=choice)
    page = Page()
    made = agent.conversation(page.send_bytes, page.send_text)._addressee
    assert isinstance(made, GeminiAddresseeJudge) is judged
    await agent.aclose()
