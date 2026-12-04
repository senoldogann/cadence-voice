import importlib.util
from pathlib import Path

from livekit import api

PATH = Path(__file__).resolve().parent.parent / "examples/web-client/token_server.py"


def load():
    spec = importlib.util.spec_from_file_location("token_server", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENV = {
    "LIVEKIT_URL": "wss://example.livekit.cloud",
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "x" * 40,
}


def test_token_is_scoped_to_one_fresh_room_and_expires():
    server = load()
    first, second = server.make_token(ENV), server.make_token(ENV)
    assert first["url"] == ENV["LIVEKIT_URL"]
    assert first["room"] != second["room"]
    assert first["room"].startswith("cadence-")

    claims = api.TokenVerifier(ENV["LIVEKIT_API_KEY"], ENV["LIVEKIT_API_SECRET"]).verify(
        first["token"]
    )
    assert claims.video.room == first["room"]
    assert claims.video.room_join is True
    assert server.TOKEN_TTL.total_seconds() == 15 * 60


def test_server_refuses_to_start_without_credentials(monkeypatch, capsys):
    server = load()
    for key in ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(server, "load_dotenv", lambda *_: None)
    assert server.main() == 2
    assert "LIVEKIT_API_KEY" in capsys.readouterr().err
