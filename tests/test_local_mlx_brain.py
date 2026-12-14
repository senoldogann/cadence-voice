"""The MLX brain's cache bookkeeping, with a fake engine: no model, no GPU."""

import asyncio
import dataclasses
import threading
from collections.abc import Iterator
from typing import cast

import pytest

from cadence.local.mlx_brain import FAST_BATCH_TOKENS, MlxBrain, MlxEngine, MlxRuntime
from cadence.locales.live import LocalCopy
from cadence.locales.voice_tr import LOCAL


class FakeEngine:
    """Characters are tokens. The cache is a list; like the real one, the last token that was
    sampled is not in it (it is fed only when the next one is wanted)."""

    def __init__(self, replies: list[str], *, trimmable: bool = True) -> None:
        self.replies = list(replies)
        self.trimmable = trimmable
        self.cache: list[int] = []
        self.decoding = threading.Event()
        self.fed: list[int] = []  # how many prompt tokens each stream() call was given
        self.loaded = 0

    def load(self) -> None:
        self.loaded += 1

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        # The generation prompt starts the same assistant block that history replays.
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages) + "<assistant>"
        return [ord(c) for c in text]

    def trim(self, count: int) -> None:
        if not count:
            return
        if self.trimmable:
            del self.cache[len(self.cache) - count :]
        else:
            self.cache.clear()

    def reset(self) -> None:
        self.cache.clear()

    def offset(self) -> int:
        return len(self.cache)

    def stream(self, ids: list[int], max_tokens: int) -> Iterator[tuple[str, int]]:
        self.fed.append(len(ids))
        self.decoding.set()
        self.cache.extend(ids)
        reply = self.replies.pop(0) if self.replies else "Tamam."
        for index, char in enumerate(reply[:max_tokens]):
            yield char, ord(char)
            if index < len(reply) - 1:
                self.cache.append(ord(char))  # processed when the next token is wanted


async def collect(brain: MlxBrain, text: str, notes: list[str] | None = None) -> list[str]:
    return [piece async for piece in brain.reply(text, notes or [])]


async def test_a_turn_streams_pieces_the_first_with_at_least_three_words() -> None:
    brain = MlxBrain(FakeEngine(["Tabii, bence haklısın. Başka bir şey var mı?"]), copy=LOCAL)
    pieces = await collect(brain, "Bence haklıydım")
    assert pieces == ["Tabii, bence haklısın.", "Başka bir şey var mı?"]
    await brain.aclose()


async def test_the_first_piece_of_a_reply_is_at_most_three_words() -> None:
    """The user hears nothing until the first piece exists: it is cut short on purpose."""
    brain = MlxBrain(FakeEngine(["Tabii, bence haklısın. Başka bir şey var mı?"]), copy=LOCAL)
    pieces = await collect(brain, "Bence haklıydım")
    assert len(pieces[0].split()) <= 3
    assert " ".join(pieces) == "Tabii, bence haklısın. Başka bir şey var mı?"
    await brain.aclose()


async def test_the_second_turn_reads_only_what_is_new() -> None:
    engine = FakeEngine(["Tabii, evet.", "Güzel, devam et."])
    brain = MlxBrain(engine, copy=LOCAL)
    await brain.warm_up()
    await collect(brain, "merhaba")
    await collect(brain, "nasılsın bugün")
    whole = len(engine.encode(brain._messages("nasılsın bugün")))
    assert engine.fed[-1] < whole / 3  # the persona and the first exchange were not re-read
    assert engine.fed[-1] < 80  # the new user turn and the template marks
    await brain.aclose()


async def test_warm_up_loads_once_and_leaves_no_history_behind() -> None:
    engine = FakeEngine(["Merhaba."])
    brain = MlxBrain(engine, copy=LOCAL)
    await brain.warm_up()
    await brain.warm_up()
    assert engine.loaded == 1
    assert brain._history == []
    await brain.aclose()


async def test_an_answer_cut_short_is_remembered_only_as_far_as_it_was_given_out() -> None:
    engine = FakeEngine(["Tabii, ilk kısım. İkinci kısım burada devam ediyor.", "Peki, tamam."])
    brain = MlxBrain(engine, copy=LOCAL)
    stream = brain.reply("anlat", [])
    first = await anext(stream)
    await stream.aclose()  # the user cut in after the first piece
    assert first == "Tabii, ilk kısım."
    assert brain._history[-1] == {"role": "assistant", "content": "Tabii, ilk kısım."}
    await collect(brain, "dur")
    # the unspoken rest was cut off the cache, the shared start was kept
    assert engine.fed[-1] < 40
    await brain.aclose()


async def test_a_note_goes_to_the_model_with_the_turn() -> None:
    engine = FakeEngine(["Tamam."])
    brain = MlxBrain(engine, copy=LOCAL)
    await collect(brain, "devam", ["Önceki cevap yarıda kesildi."])
    assert "Önceki cevap yarıda kesildi." in brain._history[-2]["content"]
    await brain.aclose()


async def test_a_cache_that_cannot_be_cut_starts_over_without_breaking_the_turn() -> None:
    engine = FakeEngine(["Tabii, bir.", "Peki, iki.", "Güzel, üç."], trimmable=False)
    brain = MlxBrain(engine, copy=LOCAL)
    for text in ("bir", "iki", "üç"):
        assert await collect(brain, text)
    await brain.aclose()


async def test_the_oldest_exchanges_are_dropped_when_the_conversation_gets_too_long() -> None:
    engine = FakeEngine([f"Tabii, cevap {i}." for i in range(30)])
    brain = MlxBrain(
        engine,
        copy=dataclasses.replace(LOCAL, persona="Kısa."),
        max_context_tokens=300,
        keep_tokens=100,
    )
    sizes = []
    for i in range(30):
        await collect(brain, f"soru {i} " + "kelime " * 5)
        sizes.append(len(engine.encode(brain._messages("x"))))
    assert max(sizes) <= 300 + 80  # never past the budget
    assert brain._history[0]["content"] != "soru 0 " + "kelime " * 5
    assert min(sizes[10:]) < 300 - 60  # it fell back to the floor, not by one exchange at a time
    await brain.aclose()


async def test_a_reply_before_any_warm_up_loads_the_model_itself() -> None:
    engine = FakeEngine(["Tabii, buyur."])
    brain = MlxBrain(engine, copy=LOCAL)
    assert await collect(brain, "merhaba")
    assert engine.loaded == 1
    await brain.aclose()


async def test_a_long_conversation_is_cut_back_and_re_read_between_turns() -> None:
    engine = FakeEngine([f"Tabii, cevap {i}." for i in range(40)])
    brain = MlxBrain(
        engine,
        copy=dataclasses.replace(LOCAL, persona="Kısa."),
        max_context_tokens=400,
        keep_tokens=100,
        idle_compact_tokens=250,
    )
    await brain.warm_up()
    fed_after_compaction = []
    for i in range(40):
        await collect(brain, f"soru {i} " + "kelime " * 5)
        await asyncio.gather(*brain._background)  # the idle time before the next turn
        fed_after_compaction.append(len(engine.encode(brain._messages("x"))))
    assert max(fed_after_compaction) <= 250 + 80
    # the turn right after a compaction reads only its own tokens, not the kept history
    assert max(engine.fed[1:]) < 100
    await brain.aclose()


async def test_a_discarded_draft_is_never_added_to_conversation_history() -> None:
    engine = FakeEngine(["A draft.", "A real reply."])
    brain = MlxBrain(engine, copy=LOCAL)
    draft = brain.reply_when_ready("A partial question", [], asyncio.Event())
    pending = asyncio.create_task(anext(draft))
    try:
        assert await asyncio.to_thread(engine.decoding.wait, 2)
        assert not pending.done()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        assert brain._history == []
        assert await collect(brain, "The next question") == ["A real reply."]
        assert len(brain._history) == 2
    finally:
        await brain.aclose()


async def test_exact_durations_keep_context_and_leave_other_questions_to_the_model() -> None:
    engine = FakeEngine(["A normal reply."])
    brain = MlxBrain(engine, copy=LOCAL)
    try:
        assert await collect(brain, "Hayır, masalı bırak. 1 saat kaç dakikadır?") == [
            "Altmış dakika."
        ]
        assert await collect(brain, "1 saat kaç dakikadır") == ["Altmış dakika."]
        assert await collect(brain, "Bir haftada kaç gün var?") == ["Yedi gün."]
        assert await collect(brain, "Dot, iki gün kaç saniye eder?") == [
            "Yüz yetmiş iki bin sekiz yüz saniye."
        ]
        assert not engine.fed
        assert brain._history[-1]["content"] == "Yüz yetmiş iki bin sekiz yüz saniye."
        assert await collect(brain, "Bir saat kaç dakikadır diye sordu.") == ["A normal reply."]
    finally:
        await brain.aclose()


async def test_a_copy_of_your_own_is_spoken_with_and_has_no_turkish_shortcuts() -> None:
    engine = FakeEngine(["Hi.", "Sixty minutes."])  # the first is read at the warm-up
    copy = LocalCopy(
        persona="You are Aria.",
        warmup="Hello",
        note="(Note: {notes})",
        exact_answer=None,
        openers=("well",),
    )
    brain = MlxBrain(engine, copy=copy)
    try:
        await brain.warm_up()
        assert await collect(brain, "1 saat kaç dakikadır", ["Be brief."]) == ["Sixty minutes."]
        assert brain._messages("x")[0] == {"role": "system", "content": "You are Aria."}
        assert brain._history[-2]["content"] == "1 saat kaç dakikadır\n\n(Note: Be brief.)"
    finally:
        await brain.aclose()


def test_a_brain_on_a_shared_runtime_cannot_speak_with_another_persona() -> None:
    runtime = MlxRuntime(cast(MlxEngine, FakeEngine([])), LOCAL)
    try:
        with pytest.raises(ValueError, match="runtime's LocalCopy"):
            MlxBrain(runtime, copy=dataclasses.replace(LOCAL, persona="Kısa."))
    finally:
        runtime.close()


def test_a_local_copy_keeps_its_notes_placeholder() -> None:
    with pytest.raises(ValueError, match="notes"):
        dataclasses.replace(LOCAL, note="(Not)")


async def test_a_revised_prefix_is_trimmed_without_becoming_a_turn() -> None:
    engine = FakeEngine(["Discarded.", "The actual answer."])
    brain = MlxBrain(engine, copy=LOCAL)
    try:
        brain.prime("Please tell me about Monday")
        brain.prime("Please tell me about Wednesday")
        assert await collect(brain, "Please tell me about Tuesday") == ["The actual answer."]
        assert len(engine.fed) == 2
        assert engine.fed[1] < engine.fed[0]
        assert [line["content"] for line in brain._history] == [
            "Please tell me about Tuesday",
            "The actual answer.",
        ]
    finally:
        await brain.aclose()


async def test_keeping_warm_runs_the_model_and_leaves_the_conversation_as_it_was() -> None:
    engine = FakeEngine(["Merhaba.", "Evet.", "Tabii, buyur."])
    brain = MlxBrain(engine, copy=LOCAL)
    try:
        await brain.keep_warm()  # nothing has been read yet: there is nothing to keep
        assert engine.loaded == 0
        await brain.warm_up()
        held, passes = list(engine.cache), len(engine.fed)
        await brain.keep_warm()
        assert len(engine.fed) == passes + 1
        assert engine.cache == held  # the token it produced was taken out again
        assert await collect(brain, "merhaba") == ["Tabii, buyur."]
    finally:
        await brain.aclose()


async def test_keeping_warm_stays_out_of_a_turn() -> None:
    engine = FakeEngine(["Merhaba.", "Tabii, bir. İki."])
    brain = MlxBrain(engine, copy=LOCAL)
    try:
        await brain.warm_up()
        stream = brain.reply("merhaba", [])
        assert await anext(stream) == "Tabii, bir."
        passes = len(engine.fed)
        await brain.keep_warm()  # the reply is still using the model
        assert len(engine.fed) == passes
        await stream.aclose()
    finally:
        await brain.aclose()


class TerseEngine(FakeEngine):
    """A template that ends in one token, so that little is left to read after an early prefix."""

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        return [ord(c) for c in "".join(f"<{m['role']}>{m['content']}" for m in messages) + ">"]


async def test_a_short_rest_after_an_early_prefix_is_read_as_a_wider_batch() -> None:
    engine = TerseEngine(["x", "Tamam, dinlen.", "x", "Tabii, olur."])
    brain = MlxBrain(engine, copy=LOCAL)
    try:
        brain.prime("Bugün çok")
        await collect(brain, "Bugün çok yoruldum")  # ten tokens are left: the slow size
        assert engine.fed[-1] == FAST_BATCH_TOKENS
        assert "".join(map(chr, engine.cache)).count("Bugün çok yoruldum") == 1
        brain.prime("Yarın izin alsa")
        await collect(brain, "Yarın izin alsam")  # two are left: a read that short is fast
        assert engine.fed[-1] == 2
    finally:
        await brain.aclose()


async def test_an_interrupted_reply_drops_unheard_words_from_the_next_prompt() -> None:
    engine = FakeEngine(["İlk cümle bu. İkincisi henüz duyulmadı.", "Dinliyorum."])
    brain = MlxBrain(engine, copy=LOCAL)
    try:
        await collect(brain, "Bir örnek ver.")
        await brain.keep_heard("İlk cümle")
        await collect(brain, "Bir dakika, başka bir şey soracağım.")
        prompt = "".join(map(chr, engine.cache))
        assert "<assistant>İlk cümle</>" in prompt
        assert "duyulmadı" not in prompt
    finally:
        await brain.aclose()
