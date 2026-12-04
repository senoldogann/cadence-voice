"""The addressee judge without the network: prefilter, request, verdicts, and the bridge's drop."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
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


def test_the_request_holds_the_prompt_the_last_lines_and_a_two_value_schema() -> None:
    context = [("user", f"line {n}") for n in range(6)]
    body = addressee.judge_request("PROMPT", context, NAME_CALL)
    assert body["systemInstruction"]["parts"][0]["text"] == "PROMPT"
    text = body["contents"][0]["parts"][0]["text"]
    assert "line 1" not in text
    assert "line 2" in text
    assert "line 5" in text
    assert NAME_CALL in text
    config = body["generationConfig"]
    assert config["responseSchema"]["properties"]["to"]["enum"] == ["assistant", "other"]
    assert config["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert (
        "(nothing yet)" in addressee.judge_request("P", [], "x")["contents"][0]["parts"][0]["text"]
    )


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


def test_the_judge_is_made_only_with_a_prompt_a_key_and_the_flag_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CADENCE_ADDRESSEE_JUDGE", raising=False)
    assert addressee.make_judge("prompt") is None  # no key
    assert addressee.make_judge("", "key") is None  # the copy has no prompt
    assert isinstance(addressee.make_judge("prompt", "key"), GeminiAddresseeJudge)
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    assert addressee.make_judge("prompt") is not None
    for flag in ("off", "0", "no", "False"):
        monkeypatch.setenv("CADENCE_ADDRESSEE_JUDGE", flag)
        assert addressee.make_judge("prompt") is None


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
    return GeminiAddresseeJudge("PROMPT", "test-key", timeout_s=timeout_s), server, seen


async def test_the_judge_posts_with_the_key_in_a_header(monkeypatch: pytest.MonkeyPatch) -> None:
    async def other(_: web.Request) -> web.Response:
        return web.json_response(reply('{"to": "other"}'))

    judge, server, seen = await judge_against(monkeypatch, other)
    try:
        verdict = await judge.judge([("assistant", "Buyrun.")], NAME_CALL)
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
    judge = GeminiAddresseeJudge("PROMPT", "test-key", timeout_s=1.0)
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


async def test_a_line_the_judge_finds_for_someone_else_gets_no_answer() -> None:
    judge = FakeJudge("other")
    conversation, page = with_judge(judge)
    await say(conversation, NAME_CALL)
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
async def test_a_late_failed_or_empty_verdict_never_drops(judge: FakeJudge) -> None:
    conversation, page = with_judge(judge)
    await say(conversation, NAME_CALL)
    loop = asyncio.get_running_loop()
    began = loop.time()
    await answer(conversation)
    held = loop.time() - began
    assert page.audio > 0
    assert held < gemini_live.JUDGE_HOLD_MS / 1000 + 0.1  # the first audio waited 150 ms at most
    await conversation.aclose()  # the late verdict is cancelled, not left behind
    assert not conversation._judging


async def test_a_verdict_given_before_the_first_audio_is_waited_for_briefly() -> None:
    judge = FakeJudge("other", delay_s=0.05)  # in within the hold
    conversation, page = with_judge(judge)
    await say(conversation, NAME_CALL)
    await answer(conversation)
    assert page.audio == 0
    await conversation.aclose()


async def test_the_judge_waits_for_words_after_the_opener_and_asks_once() -> None:
    judge = FakeJudge("assistant")
    conversation, _page = with_judge(judge)
    await say(conversation, " Emir,")
    await say(conversation, " gel")
    assert judge.asked == []  # one word after "Emir,": too little to judge
    await say(conversation, " bak, sen de")
    await say(conversation, " makarna ister misin?")
    await asyncio.sleep(0)
    assert [line for _, line in judge.asked] == ["Emir, gel bak, sen de"]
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


async def test_the_judge_sees_the_last_lines_of_the_conversation() -> None:
    judge = FakeJudge("assistant")
    conversation, _ = with_judge(judge)
    await say(conversation, "Merhaba Dot.")
    await answer(conversation)
    await conversation._handle(
        {"serverContent": {"outputTranscription": {"text": "Merhaba!"}, "turnComplete": True}}
    )
    await say(conversation, NAME_CALL)
    await asyncio.sleep(0)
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


async def test_no_judge_wired_changes_nothing() -> None:
    conversation, page = with_judge(None)
    await say(conversation, NAME_CALL)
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


async def test_the_voice_agent_makes_one_judge_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cadence.voice import VoiceAgent

    monkeypatch.delenv("CADENCE_ADDRESSEE_JUDGE", raising=False)
    agent = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False)
    page = Page()
    first = agent.conversation(page.send_bytes, page.send_text)
    second = agent.conversation(page.send_bytes, page.send_text)
    assert first._addressee is not None
    assert first._addressee is second._addressee
    await agent.aclose()
    off = VoiceAgent(voice_en.COPY, api_key="test-key", smart_turn=False, addressee_judge=False)
    assert off.conversation(page.send_bytes, page.send_text)._addressee is None
    await off.aclose()
