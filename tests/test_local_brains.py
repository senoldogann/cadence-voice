"""Piece splitting, the Ollama and Dot brains (against small fake servers) and the routing."""

import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from cadence.local.brains import DotBrain, OllamaBrain, RoutedBrain
from cadence.local.routing import needs_dot
from cadence.local.sentences import PieceSplitter, clean_for_speech


def split(*chunks: str) -> list[str]:
    splitter, pieces = PieceSplitter(), []
    for chunk in chunks:
        pieces += splitter.feed(chunk)
    return pieces + splitter.flush()


def test_the_first_piece_is_cut_at_the_first_comma_after_a_few_words() -> None:
    pieces = split("Tamam, ", "hemen ", "bakıyorum. ", "Bir saniye.")
    assert pieces == ["Tamam, hemen bakıyorum.", "Bir saniye."]
    assert split("Evet bence haklısın, ama yine de bir bakalım. Sonra.") == [
        "Evet bence haklısın,",
        "ama yine de bir bakalım.",
        "Sonra.",
    ]


def test_a_short_opening_word_is_not_cut_off_alone() -> None:
    # "Tamam," alone would be a one-word piece: the cut waits for three words
    assert split("Tamam, bak, şöyle yapalım: önce raporu bitir.")[0] == "Tamam, bak, şöyle yapalım:"


def test_numbers_and_abbreviations_are_not_sentence_ends() -> None:
    assert split("Sürüm 3.5 çıktı, ama Dr.Ali bilmiyor. Tamam.") == [
        "Sürüm 3.5 çıktı,",
        "ama Dr.Ali bilmiyor.",
        "Tamam.",
    ]


def test_text_is_cut_into_whole_sentences_after_the_first_piece() -> None:
    pieces = split("Bir cümle, ", "ikinci kısım burada. Üç, dört. Beş altı yedi.")
    assert pieces == ["Bir cümle, ikinci kısım burada.", "Üç, dört.", "Beş altı yedi."]


def test_markdown_is_removed_before_speaking() -> None:
    assert clean_for_speech("**Önemli:** [site](https://x.y) `kod` ve\n- madde") == (
        "Önemli: site kod ve madde"
    )


def test_the_first_piece_is_cut_early_when_there_is_no_comma_to_cut_at() -> None:
    splitter = PieceSplitter(first_min_words=1, first_max_words=6)
    pieces = splitter.feed(
        "Bence hafta sonu için güzel bir plan yapabiliriz çünkü hava iyi olacak. "
    )
    assert pieces[0] == "Bence hafta sonu için güzel bir"
    assert pieces[1].endswith("iyi olacak.")


async def test_text_without_any_punctuation_is_cut_at_a_word_after_a_long_run() -> None:
    long_text = " ".join(["kelime"] * 40)
    pieces = split(long_text + " ")
    assert len(pieces) >= 2
    assert all(len(piece.split()) <= 19 for piece in pieces)


# --- Ollama --------------------------------------------------------------------------------


def ollama_app(replies: list[list[str]], seen: list[dict]) -> web.Application:
    async def chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        seen.append(body)
        response = web.StreamResponse()
        await response.prepare(request)
        for text in replies.pop(0):
            await response.write(
                json.dumps({"message": {"content": text}, "done": False}).encode() + b"\n"
            )
        await response.write(
            json.dumps({"message": {"content": ""}, "done": True}).encode() + b"\n"
        )
        return response

    app = web.Application()
    app.router.add_post("/api/chat", chat)
    return app


async def test_the_ollama_brain_streams_pieces_and_keeps_the_conversation() -> None:
    seen: list[dict] = []
    server = TestServer(ollama_app([["Merhaba, ", "nasılsın? ", "İyi misin?"], ["İyiyim."]], seen))
    await server.start_server()
    brain = OllamaBrain("test-model", host=f"http://127.0.0.1:{server.port}")
    first = [piece async for piece in brain.reply("selam", [])]
    second = [piece async for piece in brain.reply("nasılsın", ["Sakin konuş."])]
    await brain.aclose()
    await server.close()
    assert first[0].startswith("Merhaba")
    assert second == ["İyiyim."]
    roles = [m["role"] for m in seen[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]  # the first turn is remembered
    assert "Sakin konuş." in seen[1]["messages"][-1]["content"]
    assert seen[0]["model"] == "test-model"


# --- Dot ------------------------------------------------------------------------------------


def dot_app(
    events: list[tuple[str, dict]], posts: list[dict], cancelled: list[str]
) -> web.Application:
    async def start(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer secret"
        posts.append(await request.json())
        return web.json_response({"id": "run_1", "thread_id": "thr_1"}, status=201)

    async def stream(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        for kind, data in events:
            frame = f"event: {kind}\ndata: {json.dumps({'data': data})}\n\n"
            await response.write(frame.encode())
        return response

    async def cancel(request: web.Request) -> web.Response:
        cancelled.append(request.match_info["run"])
        return web.json_response({}, status=202)

    app = web.Application()
    app.router.add_post("/api/runs", start)
    app.router.add_get("/api/runs/{run}/stream", stream)
    app.router.add_post("/api/runs/{run}/cancel", cancel)
    return app


async def test_the_dot_brain_speaks_its_status_and_then_its_result(tmp_path: Path) -> None:
    (tmp_path / "api-token").write_text("secret\n")
    events = [
        ("run_started", {}),
        ("first_words", {"text": ""}),
        ("first_words", {"text": "Önce takvimine bakıyorum."}),
        ("tool_call", {"tool": "calendar"}),
        (
            "run_finished",
            {"status": "done", "result": "Yarın saat üçte toplantın var. Bir şey daha?"},
        ),
    ]
    posts: list[dict] = []
    server = TestServer(dot_app(events, posts, []))
    await server.start_server()
    brain = DotBrain(base_url=f"http://127.0.0.1:{server.port}/api", home=tmp_path)
    pieces = [piece async for piece in brain.reply("yarın ne var", ["Kısa tut."])]
    second = [piece async for piece in brain.reply("tamam", [])]
    await brain.aclose()
    await server.close()
    assert pieces == [
        "Önce takvimine bakıyorum.",
        "Yarın saat üçte toplantın var.",
        "Bir şey daha?",
    ]
    assert "thread_id" not in posts[0]
    assert posts[1]["thread_id"] == "thr_1"  # one chat for the whole voice session
    assert "Kısa tut." in posts[0]["goal"]
    assert second  # the second turn ran in the same chat


async def test_dot_work_hands_status_lines_aside_and_returns_only_the_result(
    tmp_path: Path,
) -> None:
    (tmp_path / "api-token").write_text("secret\n")
    events = [
        ("first_words", {"text": "Gelen kutuna bakıyorum."}),
        (
            "narration",
            {"call_id": "t1", "tool": "mcp__dot__mail_search", "args": {"query": "is:unread"}},
        ),
        ("narration", {"call_id": "t2", "tool": "mail_read", "args": {}}),
        ("run_finished", {"status": "done", "result": "Bir fatura var. Gerisi reklam."}),
    ]
    server = TestServer(dot_app(events, [], []))
    await server.start_server()
    brain = DotBrain(base_url=f"http://127.0.0.1:{server.port}/api", home=tmp_path)
    statuses: list[str] = []

    async def on_status(text: str) -> None:
        statuses.append(text)

    result = await brain.work("maillerime bak", on_status)
    await brain.aclose()
    await server.close()
    assert statuses == ["Gelen kutuna bakıyorum.", "mail_search: is:unread", "mail_read"]
    assert result == "Bir fatura var. Gerisi reklam."


async def test_dots_answer_is_taken_when_it_calls_finish_and_the_run_is_left_alone(
    tmp_path: Path,
) -> None:
    (tmp_path / "api-token").write_text("secret\n")
    events = [
        ("tool_call", {"call_id": "f", "tool": "finish", "args": {"answer": "Acil bir şey yok."}}),
        ("goal_check", {}),
        ("run_finished", {"status": "done", "result": "Acil bir şey yok."}),
    ]
    cancels: list[str] = []
    server = TestServer(dot_app(events, [], cancels))
    await server.start_server()
    brain = DotBrain(base_url=f"http://127.0.0.1:{server.port}/api", home=tmp_path)
    result = await brain.work("maillerime bak")
    await brain.aclose()
    await server.close()
    assert result == "Acil bir şey yok."
    assert cancels == []


async def test_a_read_out_reply_never_speaks_a_tool_name(tmp_path: Path) -> None:
    (tmp_path / "api-token").write_text("secret\n")
    events = [
        ("narration", {"call_id": "t1", "tool": "mail_search", "args": {"query": "x"}}),
        ("run_finished", {"status": "done", "result": "Tamam."}),
    ]
    server = TestServer(dot_app(events, [], []))
    await server.start_server()
    brain = DotBrain(base_url=f"http://127.0.0.1:{server.port}/api", home=tmp_path)
    pieces = [piece async for piece in brain.reply("bak", [])]
    await brain.aclose()
    await server.close()
    assert pieces == ["Tamam."]


async def test_leaving_the_dot_brain_early_cancels_the_run(tmp_path: Path) -> None:
    (tmp_path / "api-token").write_text("secret")
    events = [("first_words", {"text": "Bakıyorum."}), ("narration", {"text": "Dosyayı açıyorum."})]
    cancelled: list[str] = []
    server = TestServer(dot_app(events, [], cancelled))
    await server.start_server()
    brain = DotBrain(base_url=f"http://127.0.0.1:{server.port}/api", home=tmp_path)
    stream = brain.reply("bir şey yap", [])
    assert await anext(stream) == "Bakıyorum."
    await stream.aclose()
    await brain.aclose()
    await server.close()
    assert cancelled == ["run_1"]


# --- routing --------------------------------------------------------------------------------


class Scripted:
    def __init__(self, *pieces: str) -> None:
        self.pieces, self.calls = pieces, []

    async def reply(self, user_text: str, notes: list[str]):
        self.calls.append(user_text)
        for piece in self.pieces:
            yield piece


async def test_a_plain_answer_never_reaches_dot() -> None:
    front, deep = Scripted("Hava güzel."), Scripted("derin")
    pieces = [p async for p in RoutedBrain(front, deep).reply("sence ne yapmalıyım", [])]
    assert pieces == ["Hava güzel."]
    assert deep.calls == []


async def test_a_request_for_work_is_acknowledged_at_once_and_dot_continues_the_speech() -> None:
    front, deep = Scripted("hayır"), Scripted("Üç toplantın var.")
    brain = RoutedBrain(front, deep, acknowledgements=("Hemen bakıyorum.",))
    pieces = [p async for p in brain.reply("takvimime bak", [])]
    assert pieces == ["Hemen bakıyorum.", "Üç toplantın var."]
    assert deep.calls == ["takvimime bak"]
    assert front.calls == []


@pytest.mark.parametrize(
    "text",
    [
        "Yarınki toplantılarımı takvimden bakar mısın?",
        "Ahmet'e bir e-posta yaz, toplantıyı ertelediğimi söyle.",
        "Masaüstündeki rapor dosyasını aç.",
        "Bugün Helsinki'de hava kaç derece, internetten bak.",
        "Bana yarın sabah dokuzda hatırlat, diş doktoruna gideceğim.",
        "Son gelen e-postalarımı özetle.",
        "Şu GitHub deposundaki testleri çalıştır.",
        "Spotify'ı aç ve sakin bir şeyler çal.",
        "Bugün hava nasıl olacak?",
        "Bu konuyu bir araştırır mısın?",
    ],
)
def test_requests_for_real_work_go_to_dot(text: str) -> None:
    assert needs_dot(text)


@pytest.mark.parametrize(
    "text",
    [
        "Merhaba, bugün nasılsın?",
        "Bugün işte çok yoruldum, canım hiçbir şey yapmak istemiyor.",
        "Türkiye'nin başkenti neresidir, biliyor musun?",
        "Kahve mi çay mı içmeliyim şu an, karar veremedim.",
        "Çocukken en sevdiğin oyun neydi, hiç düşündün mü?",
        "Bir toplantıya hazırlanıyorum ama biraz gerginim.",
        "Sence hafta sonu için güzel bir plan ne olabilir?",
        "Teşekkürler, çok yardımcı oldun.",
        "Bak, şöyle yapabiliriz: önce bitiririz.",
        "Dur dur, bir saniye, şunu sormam gerekiyor.",
    ],
)
def test_chat_stays_with_the_front_model(text: str) -> None:
    assert not needs_dot(text)


async def test_the_routed_brain_warms_up_and_closes_both_of_its_brains() -> None:
    log: list[str] = []

    class Part:
        def __init__(self, name: str) -> None:
            self.name = name

        async def warm_up(self) -> None:
            log.append(f"warm {self.name}")

        async def aclose(self) -> None:
            log.append(f"close {self.name}")

        async def reply(self, user_text: str, notes: list[str]):
            yield "x"

    brain = RoutedBrain(Part("front"), Part("deep"))
    await brain.warm_up()
    await brain.aclose()
    assert log == ["warm front", "warm deep", "close front", "close deep"]
