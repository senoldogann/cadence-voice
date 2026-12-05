"""The integration surface: ``VoiceAgent``, ``LiveCopy`` and the client script it serves."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

import cadence
from cadence.local.gemini_live import setup_message
from cadence.local.server import build_app, origin_allowed
from cadence.locales import voice_en, voice_tr
from cadence.locales.live import LiveCopy
from cadence.voice import VoiceAgent, as_handler


async def _sink(_: object) -> None:
    return None


def test_the_package_exports_the_integration_names_lazily() -> None:
    assert cadence.VoiceAgent is VoiceAgent
    assert cadence.LiveCopy is LiveCopy
    with pytest.raises(AttributeError):
        _ = cadence.NoSuchThing  # type: ignore[attr-defined]


async def test_a_simple_handler_and_one_with_progress_both_work() -> None:
    async def simple(request: str) -> str:
        return f"done: {request}"

    lines: list[str] = []

    async def with_progress(request: str, on_status: object) -> str:
        await on_status("step one")  # type: ignore[operator]
        return request.upper()

    async def note(line: str) -> None:
        lines.append(line)

    async def with_option(request: str, user: str | None = None) -> str:
        return f"{request} for {user}"

    assert await as_handler(simple)("mail", note) == "done: mail"
    assert await as_handler(with_progress)("mail", note) == "MAIL"
    assert lines == ["step one"]
    assert await as_handler(with_option)("mail", note) == "mail for None"  # not given on_status


def test_a_project_brings_its_own_persona_language_and_tool() -> None:
    copy = dataclasses.replace(
        voice_tr.COPY,
        language_code="en-US",
        persona="You are Ada, the shop's assistant.",
        tool_name="ask_shop",
        tool_description="Look up orders and stock.",
    )
    setup = setup_message("m", "Kore", with_work=True, copy=copy)["setup"]
    assert setup["systemInstruction"]["parts"][0]["text"] == copy.persona
    assert setup["generationConfig"]["speechConfig"]["languageCode"] == "en-US"
    tool = setup["tools"][0]["functionDeclarations"][0]
    assert (tool["name"], tool["description"]) == ("ask_shop", "Look up orders and stock.")


def test_the_default_copy_is_dots_turkish() -> None:
    setup = setup_message("m", "Kore", with_work=True)["setup"]
    assert setup["systemInstruction"]["parts"][0]["text"] == voice_tr.LIVE_PERSONA
    assert setup["generationConfig"]["speechConfig"]["languageCode"] == "tr-TR"
    assert setup["tools"][0]["functionDeclarations"][0]["name"] == "ask_dot"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"work_status": "no placeholder"}, "{status}"),
        ({"work_started": "no placeholder"}, "{request}"),
        ({"heard_note": "no placeholder"}, "{heard}"),
        ({"tool_name": "ask shop"}, "identifier"),
    ],
)
def test_a_broken_copy_fails_at_once(change: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(voice_tr.COPY, **change)


def test_the_english_copy_is_complete_and_neutral() -> None:
    setup = setup_message("m", "Kore", with_work=True, copy=voice_en.COPY)["setup"]
    assert setup["generationConfig"]["speechConfig"]["languageCode"] == "en-US"
    assert setup["tools"][0]["functionDeclarations"][0]["name"] == "ask_app"
    assert "Dot" not in voice_en.COPY.persona


def test_a_page_may_pick_only_an_offered_voice() -> None:
    agent = VoiceAgent(voice_en.COPY, voices=("Kore", "Charon"), voice="Kore", smart_turn=False)
    picked = agent.conversation(_sink, _sink, "Charon")  # type: ignore[arg-type]
    assert picked._voice == "Charon"
    unknown = agent.conversation(_sink, _sink, "Puck")  # type: ignore[arg-type]
    assert unknown._voice == "Kore"
    assert unknown._work is None  # no work handler: talk only


def test_listed_origins_may_connect_others_may_not() -> None:
    allowed = ("https://app.example.com",)
    assert origin_allowed("https://app.example.com", "127.0.0.1:8780", allowed)
    assert origin_allowed("HTTPS://App.Example.com/", "127.0.0.1:8780", allowed)  # normalized
    assert not origin_allowed("https://evil.example", "127.0.0.1:8780", allowed)
    # a page served under a real name must be listed: a rebound name proves nothing
    assert not origin_allowed("https://voice.example.com", "voice.example.com")
    assert origin_allowed(
        "https://voice.example.com", "voice.example.com", ("https://voice.example.com",)
    )
    assert origin_allowed("http://localhost:8780", "localhost:8780")
    assert origin_allowed("http://[::1]:8780", "[::1]:8780")


def test_a_client_without_an_origin_must_be_on_this_machine() -> None:
    assert origin_allowed(None, "127.0.0.1:8780", remote="127.0.0.1")
    assert origin_allowed(None, "127.0.0.1:8780", remote="::1")
    assert not origin_allowed(None, "voice.example.com", remote="203.0.113.7")
    assert not origin_allowed(None, "voice.example.com", remote=None)


async def test_the_hosts_authorize_hook_decides_after_the_origin() -> None:
    def factory(_: web.WebSocketResponse) -> object:
        raise RuntimeError("reached the factory")

    async def authorize(request: web.Request) -> bool:
        return request.query.get("token") == "s3cret"

    app = build_app(factory, authorize=authorize)  # type: ignore[arg-type]
    async with TestClient(TestServer(app)) as http:
        assert (await http.get("/ws")).status == 401
        assert (await http.get("/ws?token=wrong")).status == 401
        async with http.ws_connect("/ws?token=s3cret") as ws:
            await ws.receive()  # past both checks


async def test_a_listed_site_may_load_the_client_and_its_sounds() -> None:
    parent = web.Application()
    VoiceAgent(voice_en.COPY, smart_turn=False, allowed_origins=["https://app.example.com/"]).mount(
        parent, "/voice"
    )
    async with TestClient(TestServer(parent)) as http:
        for path in ("/voice/static/cadence-voice.js", "/voice/static/worklets.js"):
            listed = await http.get(path, headers={"Origin": "https://app.example.com"})
            assert listed.headers["Access-Control-Allow-Origin"] == "https://app.example.com"
            other = await http.get(path, headers={"Origin": "https://evil.example"})
            assert "Access-Control-Allow-Origin" not in other.headers


async def test_conversation_on_an_own_transport_uses_smart_turn_after_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = object()
    monkeypatch.setattr("cadence.voice.load_turn_judge", lambda: judge)
    agent = VoiceAgent(voice_en.COPY)
    assert agent.conversation(_sink, _sink)._turn is None  # type: ignore[arg-type]
    await agent.load()
    assert agent.conversation(_sink, _sink)._turn is not None  # type: ignore[arg-type]


async def test_an_allowed_origin_reaches_the_socket() -> None:
    def factory(_: web.WebSocketResponse) -> object:
        raise RuntimeError("reached the factory")

    app = build_app(factory, allowed_origins=["https://app.example.com"])  # type: ignore[arg-type]
    async with TestClient(TestServer(app)) as http:
        refused = await http.get("/ws", headers={"Origin": "https://evil.example"})
        assert refused.status == 403
        async with http.ws_connect("/ws", headers={"Origin": "https://app.example.com"}) as ws:
            await ws.receive()  # the server got past the origin check and into the factory


async def test_the_embed_example_wires_a_shop_into_the_voice() -> None:
    path = Path(__file__).parents[1] / "examples" / "embed" / "app.py"
    spec = importlib.util.spec_from_file_location("embed_example", path)
    assert spec is not None
    assert spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    lines: list[str] = []

    async def note(line: str) -> None:
        lines.append(line)

    assert "shipped" in await example.work("where is order 1042", note)
    assert lines == ["looking the order up"]
    assert example.COPY.tool_name == "ask_shop"
    assert example.COPY.language_code == "en-US"


async def test_voice_agent_asks_for_a_ticket_before_it_starts_a_session() -> None:
    """The hook is the server's: a wrong or missing ticket closes with 1008, and no session
    starts (that would open Gemini)."""

    async def authenticate(message: str) -> bool:
        return message == "good"

    agent = VoiceAgent(voice_en.COPY, smart_turn=False, authenticate=authenticate, auth_timeout=0.2)
    async with TestClient(TestServer(agent.app())) as http:
        async with http.ws_connect("/ws") as ws:
            await ws.send_str("nope")
            refused = await ws.receive(timeout=1)
            assert refused.type == WSMsgType.CLOSE
            assert refused.data == 1008
        async with http.ws_connect("/ws") as ws:
            missing = await ws.receive(timeout=1)  # nothing arrives within auth_timeout
            assert missing.type == WSMsgType.CLOSE
            assert missing.data == 1008


async def test_mounted_under_a_prefix_the_page_and_its_client_are_served() -> None:
    parent = web.Application()
    VoiceAgent(voice_tr.COPY, smart_turn=False).mount(parent, "/voice")
    async with TestClient(TestServer(parent)) as http:
        bare = await http.get("/voice", allow_redirects=False)
        assert (bare.status, bare.headers["Location"]) == (302, "/voice/")
        page = await http.get("/voice/")
        assert 'src="static/cadence-voice.js"' in await page.text()
        client = await http.get("/voice/static/cadence-voice.js")
        assert client.status == 200
        assert "function CadenceVoice" in await client.text()
        assert (await http.get("/voice/static/worklets.js")).status == 200
        assert (await http.get("/voice/health")).status == 200
