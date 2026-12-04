"""The server: the origin check, the hello, and a real WebSocket round trip."""

import pytest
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
