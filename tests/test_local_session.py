"""The session's speaking, interruption and bookkeeping, with a fake clock, mouth and ears."""

import asyncio
import json

import numpy as np
import pytest

from cadence.local import protocol
from cadence.local.session import Session
from cadence.local.vad import WINDOW_SAMPLES, SpeechDetector

CHUNK_S = 0.1
CHUNK = b"\x01\x00" * int(protocol.SPEAKER_RATE * CHUNK_S)  # sound: silence is a pause


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Mouth:
    """Yields ``chunks`` 100 ms chunks at once, the way a fast synthesizer does."""

    def __init__(self, chunks: int = 20, fail_after: int | None = None) -> None:
        self.chunks, self.fail_after = chunks, fail_after
        self.texts: list[str] = []

    async def synthesize(self, text):
        self.texts.append(text)
        for index in range(self.chunks):
            if self.fail_after is not None and index == self.fail_after:
                raise RuntimeError("engine died")
            yield CHUNK


class Wire:
    def __init__(self) -> None:
        self.audio: list[bytes] = []
        self.messages: list[dict] = []

    async def send_bytes(self, data: bytes) -> None:
        self.audio.append(data)

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))

    def kinds(self) -> list[str]:
        return [
            m["type"] if m["type"] != "speech" else f"speech-{m['phase']}" for m in self.messages
        ]


def scripted_detector(*probabilities: float) -> SpeechDetector:
    scores = iter(probabilities)
    return SpeechDetector(lambda window: next(scores))


MIC_WINDOW = np.zeros(WINDOW_SAMPLES, dtype=np.int16).tobytes()


def make(mouth=None, detector=None, **callbacks):
    clock, wire = FakeClock(), Wire()
    session = Session(
        wire.send_bytes,
        wire.send_text,
        detector=detector or scripted_detector(*([0.0] * 100)),
        synth=mouth or Mouth(),
        clock=clock,
        **callbacks,
    )
    return session, wire, clock


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_speaking_streams_audio_and_marks_the_speech_start_and_end():
    session, wire, _ = make(Mouth(chunks=3))
    speech_id = await session.say("merhaba")
    await settle()
    assert speech_id == 1
    assert wire.kinds() == ["state", "speech-start", "speech-end"]
    assert len(wire.audio) == 3


async def test_the_speaker_is_playing_until_the_audio_sent_has_played():
    session, _, clock = make(Mouth(chunks=20))  # 2 s of audio, sent at once
    await session.say("uzun bir cümle")
    await settle()
    assert session.playing
    clock.now += 1.9
    assert session.playing
    clock.now += 0.2
    assert not session.playing


async def test_speech_by_the_user_while_the_agent_plays_stops_it_at_once():
    cuts = []
    session, wire, clock = make(detector=scripted_detector(0.9, 0.9), on_interruption=cuts.append)
    await session.say("uzun bir cümle")
    await settle()
    clock.now += 0.7
    await session.feed_mic(MIC_WINDOW * 2)  # two windows of speech: the detector says "start"
    assert wire.kinds()[-1] == "stop"
    assert not session.playing
    (cut,) = cuts
    assert cut.speech_id == 1
    assert cut.heard_s == pytest.approx(0.7)
    assert cut.total_s == pytest.approx(2.0)


async def test_speech_by_the_user_while_the_agent_is_silent_stops_nothing():
    session, wire, _ = make(detector=scripted_detector(0.9, 0.9))
    await session.feed_mic(MIC_WINDOW * 2)
    assert "stop" not in wire.kinds()


async def test_the_stop_is_not_sent_for_audio_that_already_finished_playing():
    session, wire, clock = make(Mouth(chunks=2), detector=scripted_detector(0.9, 0.9))
    await session.say("kısa")
    await settle()
    clock.now += 5.0
    await session.feed_mic(MIC_WINDOW * 2)
    assert "stop" not in wire.kinds()


async def test_a_new_speech_replaces_the_one_that_is_playing():
    session, wire, _ = make(Mouth(chunks=20))
    await session.say("birinci")
    await settle()
    second = await session.say("ikinci")
    await settle()
    assert second == 2
    assert wire.kinds().count("stop") == 1
    assert (
        wire.kinds().index("stop") < len(wire.kinds()) - 2
    )  # the stop comes before the new speech


async def test_a_failing_engine_ends_the_speech_instead_of_hanging_the_session(caplog):
    session, wire, _ = make(Mouth(chunks=5, fail_after=2))
    await session.say("merhaba")
    await settle()
    assert wire.kinds()[-1] == "speech-end"
    assert "speech synthesis failed" in caplog.text


async def test_interrupting_before_any_audio_exists_sends_no_stop():
    class Slow:
        async def synthesize(self, text):
            await asyncio.sleep(10)
            yield CHUNK

    session, wire, _ = make(Slow())
    await session.say("merhaba")
    await settle()
    cut = await session.interrupt()
    assert cut is None
    assert "stop" not in wire.kinds()


async def test_vad_events_are_reported_to_the_caller():
    seen = []
    session, _, _ = make(
        detector=scripted_detector(0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0), on_vad=seen.append
    )
    await session.feed_mic(MIC_WINDOW * 7)
    assert [event.kind for event in seen] == ["start", "pause"]


async def test_a_closed_session_ignores_the_microphone():
    session, wire, _ = make(detector=scripted_detector(0.9, 0.9))
    await session.aclose()
    await session.feed_mic(MIC_WINDOW * 2)
    assert wire.messages == []


def test_the_protocol_round_trips_and_refuses_nonsense():
    assert protocol.decode(protocol.caption("user", "merhaba", final=True)) == {
        "type": "caption",
        "who": "user",
        "text": "merhaba",
        "final": True,
    }
    for bad in ("[]", '{"no": "type"}', '{"type": 3}', "nope"):
        with pytest.raises(ValueError):  # noqa: PT011
            protocol.decode(bad)


async def test_closing_after_the_client_left_does_not_raise() -> None:
    session, wire, _ = make(Mouth(chunks=20))
    await session.say("uzun bir cümle")
    await settle()

    async def gone(_: str) -> None:
        raise ConnectionResetError("client left")

    session._send_text = gone  # the socket is closed: the stop cannot be delivered
    await session.aclose()  # must not raise
    assert wire.audio  # something had been sent before


async def test_a_short_noise_while_the_agent_talks_does_not_cut_it_off() -> None:
    seen = []
    session, wire, _ = make(
        detector=scripted_detector(*([0.9] * 3 + [0.0] * 20)), on_vad=seen.append
    )
    session._confirm_s = 0.2
    await session.say("uzun bir cümle")
    await settle()
    await session.feed_mic(MIC_WINDOW * 23)
    assert "stop" not in wire.kinds()
    assert seen == []  # the noise never reached the conversation
    assert session.playing


async def test_speech_that_lasts_cuts_the_agent_off_after_the_confirmation_time() -> None:
    seen = []
    cuts = []
    session, wire, _ = make(
        detector=scripted_detector(*([0.9] * 14)), on_vad=seen.append, on_interruption=cuts.append
    )
    session._confirm_s = 0.2
    await session.say("uzun bir cümle")
    await settle()
    await session.feed_mic(MIC_WINDOW * 4)  # speech began, not yet 0.2 s of it
    assert "stop" not in wire.kinds()
    await session.feed_mic(MIC_WINDOW * 10)
    assert wire.kinds().count("stop") == 1
    assert [event.kind for event in seen] == ["start"]  # delivered once it was confirmed
    assert len(cuts) == 1


async def test_a_suspect_that_outlives_the_agent_becomes_an_ordinary_turn() -> None:
    seen = []
    session, wire, clock = make(
        Mouth(chunks=1), detector=scripted_detector(*([0.9] * 8)), on_vad=seen.append
    )
    session._confirm_s = 0.5
    await session.say("kısa")
    await settle()
    await session.feed_mic(MIC_WINDOW * 3)  # starts while the 0.1 s of speech is playing
    clock.now += 1.0  # the speech has played out; the user is simply talking
    await session.feed_mic(MIC_WINDOW * 1)
    assert [event.kind for event in seen] == ["start"]
    assert "stop" not in wire.kinds()


async def test_streamed_noise_cannot_earn_confirmation_during_silence() -> None:
    scores = [0.95] * 3 + [0.0] * 15
    session, wire, _ = make(detector=scripted_detector(*scores), barge_in_confirm_s=0.15)
    await session.say("Anlatıyorum.")
    await settle()
    for _ in scores:
        await session.feed_mic(MIC_WINDOW)
    assert "stop" not in wire.kinds()
    assert session.playing


async def test_a_held_queue_does_not_count_as_heard() -> None:
    from cadence.local.session import DictatedSession

    clock, wire = FakeClock(), Wire()
    session = DictatedSession(
        wire.send_bytes,
        wire.send_text,
        detector=scripted_detector(0.9, 0.9),
        synth=Mouth(),
        clock=clock,
    )
    await session.say("Anlatıyorum.")
    await settle()
    clock.now += 0.4
    await session.feed_mic(MIC_WINDOW * 2)
    clock.now += 3
    assert session.heard_s() == pytest.approx(0.4)
    await session.resume()
    clock.now += 0.2
    assert session.heard_s() == pytest.approx(0.6)
    await session.aclose()


async def test_provisional_pause_releases_a_blip_without_opening_dictation() -> None:
    from cadence.local.session import DictatedSession
    from cadence.local.vad import VadEvent

    clock, wire = FakeClock(), Wire()
    seen: list[VadEvent] = []
    session = DictatedSession(
        wire.send_bytes,
        wire.send_text,
        detector=scripted_detector(*([0.95] * 3 + [0.0] * 12 + [0.95] * 5)),
        synth=Mouth(),
        clock=clock,
        on_vad=seen.append,
        barge_in_confirm_s=0.15,
    )
    await session.say("Anlatıyorum.")
    await settle()
    await session.feed_mic(MIC_WINDOW * 3)
    assert session.held
    assert not seen
    await session.feed_mic(MIC_WINDOW)
    assert not session.held
    assert wire.kinds().count("resume") == 1
    await session.feed_mic(MIC_WINDOW * 11)
    assert not seen
    assert session.playing
    await session.feed_mic(MIC_WINDOW * 5)
    assert [event.kind for event in seen] == ["start"]
    assert session.held
    assert "stop" not in wire.kinds()
    await session.aclose()


async def test_a_fading_knock_does_not_pause_but_sustained_soft_speech_does() -> None:
    from cadence.local.session import DictatedSession

    clock, wire = FakeClock(), Wire()
    knock = [0.68, 0.76, 0.83, 0.60, 0.44, 0.44]
    session = DictatedSession(
        wire.send_bytes,
        wire.send_text,
        detector=scripted_detector(*(knock + [0.0] * 12 + [0.75] * 7)),
        synth=Mouth(),
        clock=clock,
        barge_in_confirm_s=0.15,
    )
    await session.say("Anlatıyorum.")
    await settle()
    await session.feed_mic(MIC_WINDOW * 18)
    assert "gate" not in wire.kinds()
    await session.feed_mic(MIC_WINDOW * 7)
    assert session.held
    await session.aclose()


SILENCE = bytes(len(CHUNK))  # 100 ms of digital silence: a pause


class PausingMouth:
    """Every piece is ``chunks`` of sound and then a pause, the way the voice ends a sentence."""

    def __init__(self, chunks: int) -> None:
        self.chunks = chunks

    async def synthesize(self, text):
        for _ in range(self.chunks):
            yield CHUNK
        yield SILENCE


async def pieces_of(*texts: str):
    for text in texts:
        yield text


async def test_a_pause_is_played_between_two_pieces_and_not_after_the_last() -> None:
    session, wire, clock = make(PausingMouth(chunks=1))
    await session.speak(pieces_of("Bir.", "İki."))
    await settle()
    assert wire.audio == [CHUNK, SILENCE, CHUNK]
    assert wire.kinds() == ["state", "speech-start", "speech-end"]
    clock.now += 0.31  # the two words and the pause between them
    assert not session.playing


async def test_a_pause_between_pieces_is_time_heard_without_words() -> None:
    cuts = []
    session, _, clock = make(
        PausingMouth(chunks=5), detector=scripted_detector(0.9, 0.9), on_interruption=cuts.append
    )
    await session.speak(pieces_of("Bir iki.", "Üç dört.", "Beş altı."))
    await settle()
    clock.now += 0.85  # the first piece, the pause after it, and half of the second piece
    await session.feed_mic(MIC_WINDOW * 2)
    (cut,) = cuts
    assert cut.spoken_text == "Bir iki. Üç"
    assert cut.total_s == pytest.approx(1.7)  # the pause after the last piece was never sent


async def test_a_voice_over_the_last_moment_of_an_answer_does_not_cut_it() -> None:
    seen, cuts = [], []
    session, wire, clock = make(
        detector=scripted_detector(0.9, 0.9), on_vad=seen.append, on_interruption=cuts.append
    )
    await session.say("uzun bir cümle")  # two seconds, all of it sent
    await settle()
    clock.now += 1.5
    await session.feed_mic(MIC_WINDOW * 2)
    assert [event.kind for event in seen] == ["start"]  # the user's own turn has begun
    assert "stop" not in wire.kinds()
    assert session.playing
    assert not cuts


async def test_a_voice_over_the_last_moment_of_an_answer_does_not_hold_it() -> None:
    from cadence.local.session import DictatedSession

    clock, wire = FakeClock(), Wire()
    seen = []
    session = DictatedSession(
        wire.send_bytes,
        wire.send_text,
        detector=scripted_detector(*([0.95] * 6)),
        synth=Mouth(),
        clock=clock,
        on_vad=seen.append,
        barge_in_confirm_s=0.15,
    )
    await session.say("Anlatıyorum.")
    await settle()
    clock.now += 1.5
    await session.feed_mic(MIC_WINDOW * 4)
    assert seen == []  # not yet long enough to be a voice
    await session.feed_mic(MIC_WINDOW * 2)
    assert [event.kind for event in seen] == ["start"]
    assert not session.held
    assert "gate" not in wire.kinds()
    await session.aclose()


async def test_a_blip_over_the_last_moment_of_an_answer_is_still_ignored() -> None:
    from cadence.local.session import DictatedSession

    clock, wire = FakeClock(), Wire()
    seen = []
    session = DictatedSession(
        wire.send_bytes,
        wire.send_text,
        detector=scripted_detector(*([0.95] * 3 + [0.0] * 12)),
        synth=Mouth(),
        clock=clock,
        on_vad=seen.append,
        barge_in_confirm_s=0.15,
    )
    await session.say("Anlatıyorum.")
    await settle()
    clock.now += 1.5
    await session.feed_mic(MIC_WINDOW * 15)
    assert seen == []
    assert "gate" not in wire.kinds()
    await session.aclose()


async def test_a_new_speech_follows_the_last_moment_of_an_answer_and_does_not_cut_it() -> None:
    session, wire, clock = make(Mouth(chunks=20))
    await session.say("uzun bir cümle")  # two seconds, all of it sent
    await settle()
    clock.now += 1.5
    await session.say("Olur.")
    await settle()
    assert "stop" not in wire.kinds()
    assert len(wire.audio) == 40
    clock.now += 0.4  # the first answer has 0.1 s left; the second has not begun to play
    assert session.heard_s() == pytest.approx(0.0)
    clock.now += 0.3
    assert session.heard_s() == pytest.approx(0.2)
