"""The server: the origin check, the hello, and a real WebSocket round trip."""

import asyncio
import contextlib

import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from cadence.local import protocol
from cadence.local.server import build_app, origin_allowed
from cadence.local.session import Session
from cadence.local.testing import ToneSynth
from cadence.local.vad import SpeechDetector


def factory(ws):
    return Session(
        ws.send_bytes,
        ws.send_str,
        detector=SpeechDetector(lambda window: 0.0),
        synth=ToneSynth(0.3),
    )


@pytest.mark.parametrize(
    ("origin", "host", "allowed"),
    [
        (None, "127.0.0.1:8780", True),  # a script on this machine
        ("http://127.0.0.1:8780", "127.0.0.1:8780", True),  # our own page
        ("https://evil.example", "127.0.0.1:8780", False),
        ("http://evil.example", "127.0.0.1:8780", False),
        ("http://127.0.0.1:9999", "127.0.0.1:8780", False),  # another local page
        ("null", "127.0.0.1:8780", False),  # a sandboxed or file page
    ],
)
def test_only_our_own_page_or_a_script_may_open_the_socket(origin, host, allowed):
    assert origin_allowed(origin, host, remote="127.0.0.1") is allowed


async def client(test_controls=False):
    server = TestServer(build_app(factory, test_controls=test_controls))
    http = TestClient(server)
    await http.start_server()
    return http


async def test_the_server_greets_with_the_audio_formats():
    http = await client()
    async with http.ws_connect("/ws") as ws:
        assert protocol.decode((await ws.receive()).data) == {
            "type": "hello",
            "mic_rate": 16000,
            "speaker_rate": 24000,
        }
    await http.close()


async def test_a_page_of_another_origin_is_refused():
    http = await client()
    response = await http.get("/ws", headers={"Origin": "https://evil.example"})
    assert response.status == 403
    await http.close()


async def test_speech_can_only_be_triggered_when_test_controls_are_on():
    for enabled in (False, True):
        http = await client(test_controls=enabled)
        async with http.ws_connect("/ws") as ws:
            await ws.receive()  # hello
            await ws.send_str(protocol.encode(type="say", text="merhaba"))
            heard_audio = False
            try:
                for _ in range(10):
                    message = await ws.receive(timeout=0.5)
                    heard_audio = heard_audio or message.type.name == "BINARY"
            except TimeoutError:
                pass
        assert heard_audio is enabled
        await http.close()


async def test_the_page_and_its_worklets_are_served():
    http = await client()
    assert (await http.get("/")).status == 200
    worklets = await http.get("/static/worklets.js")
    assert worklets.status == 200
    assert "registerProcessor('speaker-player'" in await worklets.text()
    assert (await http.get("/health")).status == 200
    await http.close()


async def test_a_malformed_control_message_is_ignored_not_fatal():
    http = await client(test_controls=True)
    async with http.ws_connect("/ws") as ws:
        await ws.receive()
        await ws.send_str("not json")
        await ws.send_str(protocol.encode(type="hello"))
        await ws.send_bytes(bytes(640))  # and the socket still takes audio
        await ws.close()
    await http.close()


class RecordingSession:
    """A stand-in session: each audio frame and each ``say`` is echoed, so a test can wait."""

    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.audio: list[bytes] = []
        self.said: list[str] = []
        self.started = False
        self.closed = False
        self._ws = ws

    async def feed_mic(self, pcm: bytes) -> None:
        self.audio.append(pcm)
        await self._ws.send_str("mic")

    async def say(self, text: str) -> int:
        self.said.append(text)
        await self._ws.send_str("said:" + text)
        return 1

    async def start(self) -> None:
        self.started = True

    async def aclose(self) -> None:
        self.closed = True


def recording_app(**options: object) -> tuple[web.Application, dict[str, RecordingSession]]:
    box: dict[str, RecordingSession] = {}

    def factory(ws: web.WebSocketResponse) -> RecordingSession:
        box["session"] = RecordingSession(ws)
        return box["session"]

    return build_app(factory, **options), box  # type: ignore[arg-type]


async def test_without_authenticate_the_first_frames_are_read_as_today() -> None:
    """No ticket hook: the server greets at once, and the first frames are audio and control."""
    app, box = recording_app(test_controls=True)
    async with TestClient(TestServer(app)) as http, http.ws_connect("/ws") as ws:
        hello = protocol.decode((await ws.receive()).data)
        assert hello == {"type": "hello", "mic_rate": 16000, "speaker_rate": 24000}
        await ws.send_bytes(b"\x01\x02")
        assert (await ws.receive(timeout=1)).data == "mic"
        await ws.send_str(protocol.encode(type="say", text="merhaba"))
        assert (await ws.receive(timeout=1)).data == "said:merhaba"
    session = box["session"]
    assert session.started is True
    assert session.audio == [b"\x01\x02"]
    assert session.said == ["merhaba"]
    assert session.closed is True


async def test_a_valid_ticket_is_consumed_and_then_audio_flows() -> None:
    ticket = protocol.encode(type="say", text="secret")
    seen: list[str] = []

    async def authenticate(message: str) -> bool:
        seen.append(message)
        return message == ticket

    app, box = recording_app(authenticate=authenticate, test_controls=True)
    async with TestClient(TestServer(app)) as http, http.ws_connect("/ws") as ws:
        await ws.send_str(ticket)  # looks like a control message; auth must eat it
        hello = protocol.decode((await ws.receive(timeout=1)).data)
        assert hello["type"] == "hello"
        await ws.send_str(protocol.encode(type="hello"))
        await ws.send_str(protocol.encode(type="say", text="merhaba"))
        assert (await ws.receive(timeout=1)).data == "said:merhaba"
        await ws.send_bytes(b"\x01\x02")
        assert (await ws.receive(timeout=1)).data == "mic"
    assert seen == [ticket]
    assert box["session"].said == ["merhaba"]  # the ticket was not a `say`
    assert box["session"].audio == [b"\x01\x02"]
    assert box["session"].started is True


async def test_a_rejected_ticket_closes_before_any_audio_is_read() -> None:
    def authenticate(message: str) -> bool:
        return False

    app, box = recording_app(authenticate=authenticate, test_controls=True)
    async with TestClient(TestServer(app)) as http, http.ws_connect("/ws") as ws:
        await ws.send_str("nope")
        with contextlib.suppress(ConnectionError):
            await ws.send_bytes(b"\x01\x02")  # queued behind the ticket, or already closed
        message = await ws.receive(timeout=1)
        assert message.type == WSMsgType.CLOSE
        assert message.data == 1008
    assert "session" not in box


async def test_a_failing_check_closes_before_the_pipeline_starts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def authenticate(message: str) -> bool:
        raise RuntimeError(message)  # a check that puts the ticket in the error

    app, box = recording_app(authenticate=authenticate)
    async with TestClient(TestServer(app)) as http, http.ws_connect("/ws") as ws:
        await ws.send_str("s3cret-ticket")
        message = await ws.receive(timeout=1)
        assert message.type == WSMsgType.CLOSE
        assert message.data == 1008
        assert "s3cret-ticket" not in str(message.extra)
    assert "session" not in box
    assert "s3cret-ticket" not in caplog.text


async def test_a_missing_ticket_closes_on_timeout_before_the_pipeline_starts() -> None:
    called = False

    async def authenticate(message: str) -> bool:
        nonlocal called
        called = True
        return True

    app, box = recording_app(authenticate=authenticate, auth_timeout=0.2)
    async with TestClient(TestServer(app)) as http, http.ws_connect("/ws") as ws:
        message = await ws.receive(timeout=1)
        assert message.type == WSMsgType.CLOSE
        assert message.data == 1008
    assert called is False
    assert "session" not in box


async def test_audio_sent_before_a_ticket_is_not_read() -> None:
    called = False

    async def authenticate(message: str) -> bool:
        nonlocal called
        called = True
        return True

    app, box = recording_app(authenticate=authenticate)
    async with TestClient(TestServer(app)) as http, http.ws_connect("/ws") as ws:
        await ws.send_bytes(b"\x01\x02")
        message = await ws.receive(timeout=1)
        assert message.type == WSMsgType.CLOSE
        assert message.data == 1008
    assert called is False
    assert "session" not in box


async def test_a_client_that_leaves_before_the_ticket_starts_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    called = False

    async def authenticate(message: str) -> bool:
        nonlocal called
        called = True
        return True

    app, box = recording_app(authenticate=authenticate, auth_timeout=1.0)
    async with TestClient(TestServer(app)) as http:
        ws = await http.ws_connect("/ws")
        await ws.close()
        await asyncio.sleep(0.05)  # the server observes the close and returns
    assert called is False
    assert "session" not in box
    assert "voice session refused" not in caplog.text


async def test_the_request_check_still_refuses_before_a_ticket_is_read() -> None:
    called = False

    async def authenticate(message: str) -> bool:
        nonlocal called
        called = True
        return True

    def authorize(request: web.Request) -> bool:
        return False

    app, box = recording_app(authenticate=authenticate, authorize=authorize)
    async with TestClient(TestServer(app)) as http:
        assert (await http.get("/ws")).status == 401
    assert called is False
    assert "session" not in box
