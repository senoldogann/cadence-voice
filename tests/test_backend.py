import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from cadence.backend import (
    BackendError,
    EchoBackend,
    HttpBackend,
    ask_with_slow_callback,
    backend_from_env,
)


@pytest.fixture
async def make_server():
    servers: list[TestServer] = []

    async def start(handler) -> str:
        app = web.Application()
        app.router.add_post("/ask", handler)
        server = TestServer(app)
        await server.start_server()
        servers.append(server)
        return str(server.make_url("/ask"))

    yield start
    for server in servers:
        await server.close()


async def test_successful_call_sends_the_contract_and_the_token(make_server):
    seen = {}

    async def handler(request):
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = await request.json()
        return web.json_response({"reply": "Toplantı saat üçte."})

    backend = HttpBackend(await make_server(handler), token="secret")
    try:
        assert await backend.ask("toplantı ne zaman", session_id="room-1") == "Toplantı saat üçte."
    finally:
        await backend.aclose()
    assert seen["auth"] == "Bearer secret"
    assert seen["body"] == {"request": "toplantı ne zaman", "session_id": "room-1"}


async def test_server_errors_are_retried_then_succeed(make_server):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return web.Response(status=503)
        return web.json_response({"reply": "tamam"})

    backend = HttpBackend(await make_server(handler), retries=1, backoff_s=0)
    try:
        assert await backend.ask("x", session_id="s") == "tamam"
    finally:
        await backend.aclose()
    assert calls == 2


async def test_persistent_server_errors_surface_as_backend_error(make_server):
    async def handler(request):
        return web.Response(status=500)

    backend = HttpBackend(await make_server(handler), retries=2, backoff_s=0)
    try:
        with pytest.raises(BackendError, match="unreachable"):
            await backend.ask("x", session_id="s")
    finally:
        await backend.aclose()


async def test_client_errors_are_not_retried(make_server):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        return web.Response(status=401)

    backend = HttpBackend(await make_server(handler), retries=3, backoff_s=0)
    try:
        with pytest.raises(BackendError, match="HTTP 401"):
            await backend.ask("x", session_id="s")
    finally:
        await backend.aclose()
    assert calls == 1


@pytest.mark.parametrize("payload", [{"nope": 1}, {"reply": ""}, {"reply": 5}, ["reply"]])
async def test_malformed_replies_are_rejected(make_server, payload):
    async def handler(request):
        return web.json_response(payload)

    backend = HttpBackend(await make_server(handler), retries=0)
    try:
        with pytest.raises(BackendError, match="reply"):
            await backend.ask("x", session_id="s")
    finally:
        await backend.aclose()


async def test_a_body_that_is_not_json_is_rejected(make_server):
    async def handler(request):
        return web.Response(text="<html>oops</html>", content_type="text/html")

    backend = HttpBackend(await make_server(handler), retries=0)
    try:
        with pytest.raises(BackendError, match="not JSON"):
            await backend.ask("x", session_id="s")
    finally:
        await backend.aclose()


async def test_timeouts_become_backend_errors(make_server):
    async def handler(request):
        await asyncio.sleep(1)
        return web.json_response({"reply": "late"})

    backend = HttpBackend(await make_server(handler), timeout_s=0.05, retries=0)
    try:
        with pytest.raises(BackendError):
            await backend.ask("x", session_id="s")
    finally:
        await backend.aclose()


async def test_unreachable_host_becomes_a_backend_error():
    backend = HttpBackend("http://127.0.0.1:9/ask", timeout_s=0.5, retries=0)
    try:
        with pytest.raises(BackendError):
            await backend.ask("x", session_id="s")
    finally:
        await backend.aclose()


class SlowBackend:
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.cancelled = False

    async def ask(self, request: str, *, session_id: str) -> str:
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return "done"


async def test_slow_callback_fires_once_only_when_the_call_is_slow():
    slow_calls = []
    result = await ask_with_slow_callback(
        SlowBackend(0.2),
        "x",
        session_id="s",
        slow_after_s=0.02,
        on_slow=lambda: slow_calls.append(1),
    )
    assert result == "done"
    assert slow_calls == [1]


async def test_fast_calls_never_trigger_the_slow_callback():
    slow_calls = []
    result = await ask_with_slow_callback(
        SlowBackend(0.0),
        "x",
        session_id="s",
        slow_after_s=0.5,
        on_slow=lambda: slow_calls.append(1),
    )
    assert result == "done"
    assert slow_calls == []


async def test_cancelling_the_caller_cancels_the_backend_call():
    backend = SlowBackend(5)
    task = asyncio.create_task(
        ask_with_slow_callback(backend, "x", session_id="s", slow_after_s=1, on_slow=lambda: None)
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert backend.cancelled


async def test_a_failing_slow_callback_never_costs_the_answer(caplog):
    def explode() -> None:
        raise RuntimeError("session is closing")

    result = await ask_with_slow_callback(
        SlowBackend(0.1), "x", session_id="s", slow_after_s=0.01, on_slow=explode
    )
    assert result == "done"
    assert "slow-call callback failed" in caplog.text


async def test_a_backend_error_propagates_and_leaves_no_task_behind():
    class Broken:
        async def ask(self, request: str, *, session_id: str) -> str:
            raise BackendError("down")

    with pytest.raises(BackendError):
        await ask_with_slow_callback(
            Broken(), "x", session_id="s", slow_after_s=0.01, on_slow=lambda: None
        )
    await asyncio.sleep(0)
    stray = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert stray == []


async def test_echo_backend_speaks_no_human_language():
    reply = json.loads(await EchoBackend().ask("hello", session_id="s"))
    assert reply["echo"] == "hello"


def test_backend_factory_picks_by_environment_and_warns_about_the_echo_fallback(caplog):
    assert isinstance(backend_from_env({}), EchoBackend)
    assert "BOT_API_URL is not set" in caplog.text
    assert isinstance(backend_from_env({"BOT_API_URL": "http://bot.local/ask"}), HttpBackend)
