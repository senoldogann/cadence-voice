import pytest

from cadence.backchannel_audio import BackchannelPlayer, ClipLibrary, synthesize_to_frames


class FakeHandle:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class FakeMixer:
    def __init__(self) -> None:
        self.handles: list[FakeHandle] = []
        self.played: list[object] = []

    def play(self, audio):
        self.played.append(audio)
        handle = FakeHandle()
        self.handles.append(handle)
        return handle


def counting_synth():
    calls: list[str] = []

    async def synth(text: str):
        calls.append(text)
        return [f"frame:{text}"]

    return synth, calls


async def test_prepare_renders_each_phrase_once_and_caches_across_libraries():
    synth, calls = counting_synth()
    shared: dict = {}
    first = ClipLibrary(synth, cache=shared, key_prefix="tr")
    assert await first.prepare(["hı hı", "hmm", "hı hı"]) == 2
    assert sorted(calls) == ["hmm", "hı hı"]

    second = ClipLibrary(synth, cache=shared, key_prefix="tr")  # a later call in the same process
    await second.prepare(["hı hı", "hmm"])
    assert len(calls) == 2
    assert second.get("hmm") == ["frame:hmm"]


async def test_cache_is_separated_by_voice_or_language():
    synth, calls = counting_synth()
    shared: dict = {}
    await ClipLibrary(synth, cache=shared, key_prefix="tr").prepare(["hmm"])
    await ClipLibrary(synth, cache=shared, key_prefix="en").prepare(["hmm"])
    assert len(calls) == 2


async def test_a_failing_phrase_is_skipped_not_raised():
    async def synth(text: str):
        if text == "bad":
            raise RuntimeError("tts down")
        return [text]

    library = ClipLibrary(synth)
    await library.prepare(["good", "bad", "empty"])
    assert library.get("good") == ["good"]
    assert library.get("bad") is None


async def test_empty_audio_is_not_cached():
    async def synth(text: str):
        return []

    library = ClipLibrary(synth)
    await library.prepare(["x"])
    assert library.get("x") is None


async def test_player_plays_a_ready_clip_and_stops_the_previous_one():
    synth, _ = counting_synth()
    library = ClipLibrary(synth)
    await library.prepare(["hmm", "evet"])
    mixer = FakeMixer()
    player = BackchannelPlayer(library, mixer, to_audio=lambda source: ("wrapped", source))

    assert player.play("hmm")
    assert mixer.played[0][0] == "wrapped"
    assert player.play("evet")
    assert mixer.handles[0].stopped  # a new clip replaces the old one
    assert not mixer.handles[1].stopped
    player.stop()
    assert mixer.handles[1].stopped
    player.stop()  # idempotent


async def test_player_returns_false_when_the_clip_is_not_ready():
    library = ClipLibrary(counting_synth()[0])
    mixer = FakeMixer()
    assert BackchannelPlayer(library, mixer).play("never rendered") is False
    assert mixer.played == []


async def test_played_clip_yields_every_frame():
    synth, _ = counting_synth()
    library = ClipLibrary(synth)
    await library.prepare(["hmm"])
    mixer = FakeMixer()
    BackchannelPlayer(library, mixer).play("hmm")
    assert [frame async for frame in mixer.played[0]] == ["frame:hmm"]


# --- the LiveKit glue, against real livekit.rtc frames --------------------------------------


class _Event:
    def __init__(self, frame) -> None:
        self.frame = frame


class _Stream:
    def __init__(self, frames) -> None:
        self._frames = frames

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for frame in self._frames:
            yield _Event(frame)


class _Tts:
    def __init__(self, frames) -> None:
        self._frames = frames

    def synthesize(self, text: str):
        return _Stream(self._frames)


def _frame(rtc, rate: int, ms: int = 100):
    samples = rate * ms // 1000
    return rtc.AudioFrame(bytes(samples * 2), rate, 1, samples)


async def test_synthesize_to_frames_resamples_to_the_mixer_format():
    rtc = pytest.importorskip("livekit.rtc")
    frames = await synthesize_to_frames(_Tts([_frame(rtc, 24_000), _frame(rtc, 24_000)]), "hmm")
    assert frames
    assert {f.sample_rate for f in frames} == {48_000}
    assert {f.num_channels for f in frames} == {1}
    total_ms = sum(f.samples_per_channel for f in frames) / 48
    assert 150 <= total_ms <= 210  # 200 ms in, give or take the resampler's edge handling


async def test_synthesize_to_frames_passes_matching_frames_through():
    rtc = pytest.importorskip("livekit.rtc")
    source = _frame(rtc, 48_000)
    frames = await synthesize_to_frames(_Tts([source]), "hmm")
    assert frames == [source]
