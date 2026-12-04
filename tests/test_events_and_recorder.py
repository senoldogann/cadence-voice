import json

import pytest

from cadence.actions import Backchannel, ContextNote, Filler, PaceChanged, Takeover, action_to_dict
from cadence.events import (
    AgentSpeechInterrupted,
    AgentStateChanged,
    ReplyLatencyMeasured,
    UserSpeechEnded,
    UserSpeechStarted,
    UserTranscript,
    UserTurnCommitted,
    UserTurnLimitExceeded,
    event_from_dict,
    event_to_dict,
)
from cadence.markers import MarkerFunction
from cadence.pace import Pace
from cadence.recorder import SessionRecorder, load_events

EVENTS = [
    UserSpeechStarted(0.0),
    UserTranscript(2.0, "dün akşam işten çıkınca", True),
    UserSpeechEnded(3.0),
    UserTurnCommitted(3.5, "dün akşam işten çıkınca"),
    UserTurnLimitExceeded(30.0, "ve sonra bir şey daha oldu"),
    AgentStateChanged(31.0, "speaking"),
    AgentSpeechInterrupted(32.0, "Randevunuzu perşembe"),
    ReplyLatencyMeasured(33.0, 612.5),
]


@pytest.mark.parametrize("event", EVENTS, ids=lambda e: e.kind)
def test_every_event_survives_a_json_round_trip(event):
    assert event_from_dict(json.loads(json.dumps(event_to_dict(event)))) == event


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"type": "nope", "t": 1},
        {"type": "user_speech_started"},
        {"type": "user_speech_started", "t": 1, "x": 2},
    ],
)
def test_malformed_events_raise_value_error(bad):
    with pytest.raises(ValueError, match="event"):
        event_from_dict(bad)


def test_actions_serialise_with_their_kind_and_function_value():
    assert action_to_dict(Backchannel(1.0, "hmm", MarkerFunction.CONTINUE)) == {
        "type": "backchannel",
        "t": 1.0,
        "text": "hmm",
        "function": "continue",
    }
    assert action_to_dict(Takeover(1.0, "dur", "özetle"))["type"] == "takeover"
    assert action_to_dict(ContextNote(1.0, "resume", "dön"))["topic"] == "resume"
    assert action_to_dict(PaceChanged(1.0, Pace.FAST, "hızlı")) == {
        "type": "pace_changed",
        "t": 1.0,
        "pace": "fast",
        "hint": "hızlı",
    }
    assert action_to_dict(Filler(1.0, "şimdi", MarkerFunction.THINKING))["function"] == "thinking"


def test_recorder_writes_replayable_jsonl(tmp_path):
    path = tmp_path / "nested" / "session.jsonl"
    recorder = SessionRecorder(path)
    for event in EVENTS:
        recorder(event, [Backchannel(event.t, "hmm", MarkerFunction.CONTINUE)])
    recorder.close()
    recorder.close()  # closing twice is harmless

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(EVENTS)
    assert rows[0]["actions"][0]["type"] == "backchannel"
    assert load_events(path) == EVENTS


def test_load_events_reports_the_line_of_a_bad_row(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"event": {"type": "user_speech_started", "t": 0}}\n{"event": {"type": "x"}}\n'
    )
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        load_events(path)
