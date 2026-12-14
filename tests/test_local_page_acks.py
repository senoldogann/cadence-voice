"""The client's own "hı hı": only for someone Dot is talking with, never for side talk.

The rule is ``ackAllowed`` in ``static/cadence-voice.js``; the words it weighs are Dot's Turkish
``voice_tr.LISTENING``, which the server sends to the page. This runs the client in Node with
those rules.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cadence.locales import voice_en, voice_tr

CLIENT = Path(__file__).parents[1] / "src" / "cadence" / "local" / "static" / "cadence-voice.js"

HARNESS = r"""
const fs = require('fs');
globalThis.document = { currentScript: { src: 'http://127.0.0.1/static/cadence-voice.js' } };
globalThis.location = { href: 'http://127.0.0.1/' };
const [file, rules, cases] = process.argv.slice(-3);
require('vm').runInThisContext(fs.readFileSync(file, 'utf8'));
const compiled = CadenceVoice.compileRules(JSON.parse(rules));
console.log(JSON.stringify(JSON.parse(cases).map(([now, last, text]) =>
  [CadenceVoice.ackAllowed(now, last, text, compiled), CadenceVoice.isQuestion(text, compiled)])));
"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

COLD = -1e9  # Dot has not spoken in this session


def judged(cases: list[tuple[float, float, str]]) -> list[tuple[bool, bool]]:
    rules = json.dumps(voice_tr.LISTENING.as_message())
    done = subprocess.run(
        ["node", "-e", HARNESS, str(CLIENT), rules, json.dumps(cases)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return [(bool(a), bool(q)) for a, q in json.loads(done.stdout)]


def allowed(cases: list[tuple[float, float, str]]) -> list[bool]:
    return [ack for ack, _ in judged(cases)]


def question(texts: list[str]) -> list[bool]:
    return [asked for _, asked in judged([(0, 0, text) for text in texts])]


@needs_node
def test_no_ack_for_talk_to_someone_else_out_of_a_conversation() -> None:
    assert allowed(
        [
            (100_000, COLD, "Ayakkabılarını giy, okula geç kalıyoruz."),
            (100_000, 60_000, "Çantanı aldın mı?"),  # Dot spoke 40 s ago
        ]
    ) == [False, False]


@needs_node
def test_no_ack_for_a_line_that_calls_someone_else_even_mid_conversation() -> None:
    assert allowed(
        [
            (100_000, 95_000, "Oğlum, televizyonun sesini kıs."),
            (100_000, 95_000, "Kızım gel buraya"),
            (100_000, 95_000, "anne, ben çıkıyorum"),
        ]
    ) == [False, False, False]


@needs_node
def test_ack_in_a_conversation_or_when_dot_is_named() -> None:
    assert allowed(
        [
            (100_000, 95_000, "Tamam, yanına ne yapayım?"),
            (100_000, COLD, "Dot, bana bir fikir ver."),
            (100_000, COLD, "Bak dot şimdi şunu düşün"),
            (100_000, 95_000, "Annem yarın geliyor, ne pişireyim?"),  # "annem" is not a call
        ]
    ) == [True, True, True, True]


@needs_node
def test_a_call_word_that_does_not_stand_alone_is_not_a_call() -> None:
    assert allowed(
        [
            (100_000, 95_000, "Canım sıkılıyor, bir şey öner"),
            (100_000, 95_000, "Canımı sıkma şimdi"),
        ]
    ) == [True, True]


@needs_node
def test_naming_dot_wins_over_a_call_word() -> None:
    assert allowed(
        [
            (100_000, COLD, "Kızımın doğum günü için ne alayım Dot?"),
            (100_000, COLD, "Oğlum, bir dakika. Dot, bana bak."),
        ]
    ) == [True, True]


@needs_node
def test_a_word_that_only_contains_dot_does_not_count_as_its_name() -> None:
    assert allowed([(100_000, COLD, "Dotluk bir şey yok burada")]) == [False]


@needs_node
def test_turkish_questions_are_heard_at_the_end_of_the_line() -> None:
    assert question(
        [
            "Yarın hava güzel olacak mı",
            "Bunu sen mi yaptın, yapmadın mısın",
            "Şimdi buna ne diyorsun",
            "Akşam ne pişireceğimi bilmiyorum ama bir şey yaparım",
            "Bugün markete gittim, ekmek aldım",
            "Peki?",
        ]
    ) == [True, True, True, False, False, True]


def _run(rules: dict[str, object], cases: list[list[object]]) -> list[list[bool]]:
    done = subprocess.run(
        ["node", "-e", HARNESS, str(CLIENT), json.dumps(rules), json.dumps(cases)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result: list[list[bool]] = json.loads(done.stdout)
    return result


@needs_node
def test_a_name_given_in_capitals_still_counts() -> None:
    rules = {**voice_en.LISTENING.as_message(), "names": ["Aria"]}
    assert _run(rules, [[0, -1e9, "Aria, what's next"], [0, -1e9, "Ariana is here"]]) == [
        [True, True],
        [False, False],
    ]


@needs_node
def test_a_pattern_the_browser_cannot_read_means_no_rules_not_a_crash() -> None:
    rules = {**voice_tr.LISTENING.as_message(), "calls_other": "(unclosed"}
    assert _run(rules, [[0, -1e9, "Dot, nasılsın"]]) == [[False, False]]


@needs_node
def test_without_rules_nothing_is_a_question_or_a_call() -> None:
    rules = json.dumps(
        {
            "locale": "en",
            "names": [],
            "calls_other": "",
            "question_words": [],
            "question_suffix": "",
        }
    )
    done = subprocess.run(
        ["node", "-e", HARNESS, str(CLIENT), rules, json.dumps([[0, -1e9, "Oğlum, ne yaptın mı"]])],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(done.stdout) == [[False, False]]


@needs_node
def test_recent_audio_alone_cannot_authorize_an_ack() -> None:
    assert allowed(
        [
            (4000, 0, "Bugün yeni bir şey öğrendim"),
            (4000, 3000, ""),
            (4000, 3000, "…"),
            (4000, 3000, "Emir, gel bak, sen de makarna ister misin?"),
            (4000, 3000, "Zeynep suyu bana uzatır mısın?"),
            (4000, 3000, "Alo, beni duyuyor musun?"),
            (4000, 3000, "Dot, sence ne yapmalıyım?"),
        ]
    ) == [False, False, False, False, False, False, True]
