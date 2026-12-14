"""Single source of the replay scenarios: ``scenarios/*.json`` are generated from this file.

Adding a scenario is a few lines here instead of a hundred lines of JSON. Edit this file, then
run ``python tools/generate_scenarios.py``; a test fails when the JSON drifts from it.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "scenarios"


def started(t: float) -> dict:
    return {"type": "user_speech_started", "t": t}


def ended(t: float) -> dict:
    return {"type": "user_speech_ended", "t": t}


def clause(t: float, text: str) -> dict:
    return {"type": "user_transcript", "t": t, "text": text, "final": True}


def partial(t: float, text: str) -> dict:
    return {"type": "user_transcript", "t": t, "text": text, "final": False}


def commit(t: float, text: str) -> dict:
    return {"type": "user_turn_committed", "t": t, "text": text}


def agent(t: float, state: str) -> dict:
    return {"type": "agent_state_changed", "t": t, "state": state}


def interrupted(t: float, spoken: str) -> dict:
    return {"type": "agent_speech_interrupted", "t": t, "spoken_text": spoken}


def latency(t: float, ms: float) -> dict:
    return {"type": "reply_latency_measured", "t": t, "latency_ms": ms}


def limit(t: float, transcript: str = "") -> dict:
    return {"type": "user_turn_limit_exceeded", "t": t, "transcript": transcript}


TEXT_15_WORDS = "yarın sabah dokuzda ofise gelip raporu teslim etmem lazım ama yolda trafik olabilir diye endişeleniyorum"
TEXT_11_WORDS = "yarın sabah dokuzda ofise gelip raporu teslim etmem lazım ama tamam"
CLAUSE = "dün akşam arkadaşımla buluşmaya gittim"

SCENARIOS: list[dict] = [
    # ------------------------------------------------------------------ Turkish: backchannels
    {
        "name": "tr_stop_command_needs_no_spoken_ack",
        "description": "A standalone request for silence clears the pending continuation.",
        "locale": "tr",
        "seed": 1,
        "events": [
            interrupted(0.0, "Önce bu adımı birlikte yapalım, sonra"),
            started(0.1),
            clause(0.8, "Dot, dur!"),
            ended(0.9),
            commit(1.0, "Dot, dur!"),
            started(2.0),
            ended(3.0),
            commit(3.1, "Nasılsın?"),
        ],
        "expect": {
            "counts": {"backchannel": 0, "opener": 0},
            "notes": [],
            "reasons": {"quiet_requested": 2},
        },
    },
    {
        "name": "tr_wait_without_a_spoken_ack",
        "description": "Stay quiet for a standalone pause, but allow a question about the phrase.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            clause(1.0, "Dot, biraz bekle lütfen."),
            ended(1.1),
            commit(1.2, "Dot, biraz bekle lütfen."),
            started(3.0),
            ended(4.0),
            commit(4.1, "Biraz bekle nasıl denir?"),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"quiet_requested": 2}},
    },
    {
        "name": "tr_room_followup_across_turns",
        "description": "A short follow-up stays with the person in the room until Dot is called.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            clause(4.0, "Selin, kapıyı kapatır mısın?"),
            ended(4.2),
            commit(4.3, "Selin, kapıyı kapatır mısın?"),
            started(5.0),
            clause(6.0, "Evet, onu da."),
            ended(6.1),
            commit(6.2, "Evet, onu da."),
            started(7.0),
            ended(8.0),
            commit(8.1, "Dot, devam eder misin?"),
            started(8.5),
            ended(9.0),
            commit(9.1, "Evet, onu da."),
        ],
        "expect": {
            "counts": {"backchannel": 0},
            "reasons": {"side_talk": 2, "room_followup": 2},
        },
    },
    {
        "name": "tr_room_conversation_then_direct_address",
        "description": "Stay quiet across a second sentence to a child, then listen again when called.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            clause(4.0, "Oğlum, ayakkabılarını giy artık."),
            clause(6.0, "Servis birazdan kapıya gelir."),
            limit(7.0),
            clause(8.0, "Dot, bugün işten erken çıktım"),
            ended(9.0),
        ],
        "expect": {
            "counts": {"backchannel": 1, "takeover": 0},
            "reasons": {"side_talk": 3, "clause_boundary": 1},
        },
    },
    {
        "name": "tr_long_story_gets_sparse_backchannels",
        "description": "A 12 s story: quiet 'mm-hmm' at spaced-out clause boundaries, never in a burst; "
        "short STT segments are accumulated into one clause.",
        "locale": "tr",
        "seed": 7,
        "events": [
            started(0.0),
            clause(2.0, "dün akşam işten çıkınca"),
            ended(3.4),
            started(4.0),
            clause(4.0, "arkadaşımla buluşmaya gittim"),
            ended(6.4),
            started(7.0),
            clause(7.0, "orada eski bir arkadaşı gördük"),
            ended(9.0),
            started(9.6),
            clause(9.6, "uzun zamandır görüşmemiştik"),
            clause(12.0, "çok eski günleri konuştuk"),
            ended(12.0),
            commit(
                12.5,
                "dün akşam işten çıkınca arkadaşımla buluşmaya gittim orada eski bir arkadaşı "
                "gördük uzun zamandır görüşmemiştik çok eski günleri konuştuk",
            ),
        ],
        "expect": {
            "counts": {"backchannel": 2, "filler": 0, "takeover": 0},
            "functions": ["continue", "continue"],
            "reasons": {"too_early": 1, "cooldown": 2, "clause_boundary": 2},
            "notes": [],
            "paces": [],
        },
    },
    {
        "name": "tr_question_never_gets_backchannel",
        "description": "After a question the user waits for an answer, not for encouragement.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            clause(4.5, "bu akşam hava nasıl olacak acaba"),
            clause(9.0, "yarın bize gelir misin"),
            ended(9.5),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"question": 2}},
    },
    {
        "name": "tr_question_split_across_segments_is_still_a_question",
        "description": "'nasıl' arrives in the second STT segment; the accumulated clause still reads as a question.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            clause(2.0, "bu akşam hava durumu"),
            clause(4.5, "nasıl olacak acaba"),
            ended(5.0),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"too_early": 1, "question": 1}},
    },
    {
        "name": "tr_question_with_a_person_ending_is_recognised",
        "description": "'dün evde miydin' ends in an inflected question particle, as does 'ne yapıyorsun'.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            clause(4.5, "peki sen dün evde miydin"),
            clause(10.5, "ne yapıyorsun bütün gün orada"),
            ended(11.0),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"question": 2}},
    },
    {
        "name": "tr_hesitation_fragment_is_ignored",
        "description": "'şey... yani...' is thinking out loud, not a clause worth reacting to.",
        "locale": "tr",
        "seed": 1,
        "events": [started(0.0), clause(4.0, "şey yani"), ended(4.5)],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"short_clause": 1}},
    },
    {
        "name": "tr_bad_news_gets_empathy",
        "description": "Heavy news is answered with an empathetic sound, not a neutral 'evet'.",
        "locale": "tr",
        "seed": 3,
        "events": [
            started(0.0),
            clause(4.0, "bugün işte çok kötü bir gün geçirdim"),
            clause(10.0, "ve bir de arabam bozuldu"),
            ended(10.5),
        ],
        "expect": {
            "counts": {"backchannel": 2},
            "functions": ["empathy", "empathy"],
            "reasons": {"negative_cue": 2},
        },
    },
    {
        "name": "tr_negated_cues_are_not_bad_news",
        "description": "'kötü değil', 'sorun yok' and 'sorunsuz' contain bad-news words but mean the opposite.",
        "locale": "tr",
        "seed": 3,
        "settings": {"backchannel_cooldown_s": 0.0},
        "events": [
            started(0.0),
            clause(4.0, "aslında kötü değil gayet iyi geçti"),
            clause(8.0, "sorun yok halloldu artık"),
            clause(12.0, "sorunsuz bir gün geçirdim bugün"),
            ended(12.5),
        ],
        "expect": {
            "counts": {"backchannel": 3},
            "functions": ["continue", "continue", "continue"],
            "reasons": {"negative_cue": 0, "clause_boundary": 3},
        },
    },
    {
        "name": "tr_negation_may_come_after_a_noun",
        "description": "'kötü bir şey değil', 'korkacak bir şey yok', 'süper bir gün değildi': the "
        "negator sits three tokens after the cue and still cancels it.",
        "locale": "tr",
        "seed": 3,
        "settings": {"backchannel_cooldown_s": 0.0},
        "events": [
            started(0.0),
            clause(4.0, "bu kötü bir şey değil bence"),
            clause(8.0, "korkacak bir şey yok dedi doktor bana"),
            clause(12.0, "süper bir gün değildi açıkçası"),
            ended(12.5),
        ],
        "expect": {
            "counts": {"backchannel": 3},
            "functions": ["continue", "continue", "continue"],
            "reasons": {"negative_cue": 0, "positive_cue": 0, "clause_boundary": 3},
        },
    },
    {
        "name": "tr_real_empathy_survives_a_distant_negation",
        "description": "'kötü bir gün geçirdim ama hasta değilim': the bad day is still bad news.",
        "locale": "tr",
        "seed": 3,
        "events": [
            started(0.0),
            clause(4.0, "kötü bir gün geçirdim ama hasta değilim"),
            ended(4.5),
        ],
        "expect": {"counts": {"backchannel": 1}, "functions": ["empathy"]},
    },
    {
        "name": "tr_look_alike_words_are_not_cues",
        "description": "'hastanede', 'zorunlu' and 'Ağrı'ya' start like bad-news words but are not.",
        "locale": "tr",
        "seed": 3,
        "settings": {"backchannel_cooldown_s": 0.0},
        "events": [
            started(0.0),
            clause(4.0, "hastanede çalışıyorum bu aralar"),
            clause(8.0, "zorunlu bir toplantımız var"),
            clause(12.0, "geçen hafta Ağrı'ya gittik hep birlikte"),
            ended(12.5),
        ],
        "expect": {
            "counts": {"backchannel": 3},
            "functions": ["continue", "continue", "continue"],
            "reasons": {"negative_cue": 0},
        },
    },
    {
        "name": "tr_exclamations_and_managers_are_not_questions",
        "description": "'ne yazık ki ...' is an exclamation and 'müdür' (manager) is not the particle "
        "'mü' + 'dür': neither may silence the backchannel.",
        "locale": "tr",
        "seed": 3,
        "settings": {"backchannel_cooldown_s": 0.0},
        "events": [
            started(0.0),
            clause(4.0, "ne yazık ki çok kötü bir haber aldım"),
            clause(8.0, "geçen yıl okulu yeni müdür yönetti"),
            ended(8.5),
        ],
        "expect": {
            "counts": {"backchannel": 2},
            "functions": ["empathy", "continue"],
            "reasons": {"question": 0},
        },
    },
    {
        "name": "tr_negation_follows_the_cue_and_stops_at_the_clause_edge",
        "description": "'yok yok' is an interjection before the cue, not a negation of it.",
        "locale": "tr",
        "seed": 3,
        "settings": {"backchannel_cooldown_s": 0.0},
        "events": [
            started(0.0),
            clause(4.0, "yok yok işler çok kötü gidiyor"),
            clause(8.0, "yok, işler çok kötü gidiyor"),
            ended(8.5),
        ],
        "expect": {
            "counts": {"backchannel": 2},
            "functions": ["empathy", "empathy"],
            "reasons": {"negative_cue": 2},
        },
    },
    {
        "name": "tr_good_news_gets_interest",
        "description": "Good news is answered with interest.",
        "locale": "tr",
        "seed": 3,
        "events": [started(0.0), clause(4.0, "bugün işte terfi aldım"), ended(4.5)],
        "expect": {
            "counts": {"backchannel": 1},
            "functions": ["interest"],
            "reasons": {"positive_cue": 1},
        },
    },
    {
        "name": "tr_agent_speaking_blocks_backchannel",
        "description": "While the agent itself is talking, no quiet acknowledgement is layered on top.",
        "locale": "tr",
        "seed": 1,
        "events": [
            agent(0.5, "speaking"),
            started(1.0),
            clause(5.0, "bence bu böyle olmaz bir şeyler yapmalıyız"),
            ended(5.5),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"agent_speaking": 1}},
    },
    {
        "name": "tr_final_segment_after_the_user_went_quiet_is_not_a_boundary",
        "description": "VAD already closed the segment: the turn is probably over and a reply is coming.",
        "locale": "tr",
        "seed": 1,
        "events": [started(0.0), ended(5.0), clause(5.2, CLAUSE)],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"user_quiet": 1}},
    },
    {
        "name": "tr_backchannel_waits_until_the_clips_are_rendered",
        "description": "No budget is spent on a backchannel the user could not hear yet.",
        "locale": "tr",
        "seed": 1,
        "backchannel_audio_ready": False,
        "events": [started(0.0), clause(4.0, CLAUSE), clause(10.0, CLAUSE), ended(10.5)],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"no_audio": 2}},
    },
    {
        "name": "tr_backchannels_are_capped_per_turn",
        "description": "Even with no cooldown, a turn gets at most the configured number.",
        "locale": "tr",
        "seed": 2,
        "settings": {"backchannel_cooldown_s": 0.0, "backchannel_max_per_turn": 2},
        "events": [
            started(0.0),
            clause(4.0, CLAUSE),
            clause(6.0, CLAUSE),
            clause(8.0, CLAUSE),
            ended(8.5),
        ],
        "expect": {"counts": {"backchannel": 2}, "reasons": {"turn_cap": 1}},
    },
    {
        "name": "tr_backchannels_can_be_switched_off",
        "description": "The setting wins over everything else.",
        "locale": "tr",
        "seed": 2,
        "settings": {"backchannel_enabled": False},
        "events": [started(0.0), clause(4.0, CLAUSE), ended(4.5)],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"disabled": 1}},
    },
    {
        "name": "tr_stale_turn_does_not_leak",
        "description": "A noise-only turn that never committed must not inflate the next turn's length.",
        "locale": "tr",
        "seed": 1,
        "events": [
            started(0.0),
            ended(1.0),
            started(20.0),
            clause(22.0, "uzun uzun bir şeyler anlatıyorum"),
            ended(22.5),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"too_early": 1}},
    },
    # ------------------------------------------------------------------ Turkish: interruptions
    {
        "name": "tr_interruption_is_resumed",
        "description": "The user cuts the agent off mid-point; the next reply is told to come back to it.",
        "locale": "tr",
        "seed": 1,
        "events": [
            interrupted(5.0, "Randevunuzu perşembe günü saat ikiye aldım ve"),
            started(5.2),
            ended(8.4),
            commit(8.9, "dur bir dakika ben cumayı tercih ederim"),
        ],
        "expect": {"notes": ["resume"], "counts": {"context_note": 1}, "reasons": {"resume": 1}},
    },
    {
        "name": "tr_trivial_interruption_is_dropped",
        "description": "A one-word fragment is not worth returning to.",
        "locale": "tr",
        "seed": 1,
        "events": [
            interrupted(5.0, "tamam"),
            started(5.2),
            ended(8.4),
            commit(8.9, "dur bir dakika ben cumayı tercih ederim"),
        ],
        "expect": {"notes": [], "counts": {"context_note": 0}, "reasons": {"too_short": 1}},
    },
    {
        "name": "tr_interruption_is_resumed_only_once",
        "description": "The note applies to the next reply only, not to every later one.",
        "locale": "tr",
        "seed": 1,
        "events": [
            interrupted(5.0, "Randevunuzu perşembe günü saat ikiye aldım ve"),
            started(5.2),
            ended(8.4),
            commit(8.9, "dur bir dakika ben cumayı tercih ederim"),
            started(20.0),
            ended(23.0),
            commit(23.4, "tamam o zaman cuma olsun teşekkür ederim"),
        ],
        "expect": {"notes": ["resume"], "reasons": {"resume": 1, "no_interruption": 1}},
    },
    # ------------------------------------------------------------------ Turkish: taking the floor
    {
        "name": "tr_monologue_triggers_takeover",
        "description": "After the turn limit the agent steps in politely.",
        "locale": "tr",
        "seed": 2,
        "events": [started(0.0), limit(30.0, "ve sonra bir şey daha oldu")],
        "expect": {"counts": {"takeover": 1}, "reasons": {"taken": 1}},
    },
    {
        "name": "tr_takeover_happens_once_per_monologue",
        "description": "The limit event may repeat; the agent takes the floor once.",
        "locale": "tr",
        "seed": 2,
        "events": [started(0.0), limit(30.0), limit(30.5), limit(31.0)],
        "expect": {"counts": {"takeover": 1}, "reasons": {"taken": 1, "already_taken": 2}},
    },
    {
        "name": "tr_takeover_can_happen_again_after_the_agent_spoke",
        "description": "Once the agent has spoken, a later monologue is a new one.",
        "locale": "tr",
        "seed": 2,
        "events": [
            started(0.0),
            limit(30.0),
            agent(31.0, "speaking"),
            agent(35.0, "listening"),
            limit(65.0),
        ],
        "expect": {"counts": {"takeover": 2}, "reasons": {"taken": 2}},
    },
    # ------------------------------------------------------------------ Turkish: fillers
    {
        "name": "tr_filler_only_when_replies_are_slow",
        "description": "Two slow replies in a row make the next substantive turn open with a filler.",
        "locale": "tr",
        "seed": 4,
        "events": [
            latency(3.0, 2000),
            latency(10.0, 2200),
            started(14.0),
            ended(16.0),
            commit(16.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"filler": 1}, "reasons": {"slow_replies": 1}},
    },
    {
        "name": "tr_no_filler_when_replies_are_fast",
        "description": "Fast replies need no filler; adding one would only delay the answer.",
        "locale": "tr",
        "seed": 4,
        "settings": {"opener_enabled": False},
        "events": [
            latency(3.0, 380),
            latency(10.0, 450),
            started(14.0),
            ended(16.0),
            commit(16.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"filler": 0}, "reasons": {"fast_enough": 1}},
    },
    {
        "name": "tr_filler_stops_once_the_pipeline_is_fast_again",
        "description": "The filler does not feed on itself: only filler-free latencies are measured, "
        "so three fast replies bring the median back under the trigger.",
        "locale": "tr",
        "seed": 4,
        "events": [
            latency(1.0, 2000),
            latency(2.0, 2200),
            started(5.0),
            ended(7.0),
            commit(7.4, "bana yarınki toplantıyı özetler misin"),
            latency(9.0, 400),
            latency(12.0, 420),
            latency(15.0, 380),
            started(20.0),
            ended(22.0),
            commit(22.4, "peki ya öbür gün neler var"),
        ],
        "expect": {"counts": {"filler": 1}, "reasons": {"slow_replies": 1, "fast_enough": 1}},
    },
    {
        "name": "tr_no_filler_without_latency_history",
        "description": "A cold start never produces a filler: two measurements are needed first.",
        "locale": "tr",
        "seed": 4,
        "events": [
            started(0.0),
            ended(2.0),
            commit(2.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"filler": 0}, "reasons": {"no_latency_history": 1}},
    },
    {
        "name": "tr_no_filler_for_a_bare_acknowledgement",
        "description": "'evet tamam olur peki' needs no 'let me see', even when replies are slow.",
        "locale": "tr",
        "seed": 4,
        "settings": {"opener_enabled": False},
        "events": [
            latency(3.0, 1500),
            latency(10.0, 1600),
            started(14.0),
            ended(15.0),
            commit(15.4, "evet tamam olur peki"),
        ],
        "expect": {"counts": {"filler": 0}, "reasons": {"acknowledgement": 1}},
    },
    {
        "name": "tr_no_filler_for_a_very_short_turn",
        "description": "Two words are answered at once, even when replies are slow.",
        "locale": "tr",
        "seed": 4,
        "settings": {"opener_enabled": False},
        "events": [
            latency(3.0, 1500),
            latency(10.0, 1600),
            started(14.0),
            ended(14.8),
            commit(15.2, "saat kaç"),
        ],
        "expect": {"counts": {"filler": 0}, "reasons": {"short_turn": 1}},
    },
    {
        "name": "tr_fillers_can_be_switched_off",
        "description": "The setting wins even when every reply is slow.",
        "locale": "tr",
        "seed": 4,
        "settings": {"filler_enabled": False},
        "events": [
            latency(3.0, 1500),
            latency(10.0, 1600),
            started(14.0),
            ended(16.0),
            commit(16.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"filler": 0}, "reasons": {"disabled": 1}},
    },
    # ------------------------------------------------------------------ Turkish: pace
    {
        "name": "tr_fast_talker_gets_a_pace_hint",
        "description": "15 words in 4 s (3.75 words/s): the agent is told to be short and quick.",
        "locale": "tr",
        "seed": 5,
        "events": [started(0.0), ended(4.0), commit(4.4, TEXT_15_WORDS)],
        "expect": {"paces": ["fast"], "reasons": {"fast": 1}},
    },
    {
        "name": "tr_slow_talker_gets_a_pace_hint",
        "description": "7 words in 5 s (1.4 words/s): the agent is told to slow down.",
        "locale": "tr",
        "seed": 5,
        "events": [
            started(0.0),
            ended(5.0),
            commit(5.4, "bugün biraz düşünmek istiyorum sonra karar veririm"),
        ],
        "expect": {"paces": ["slow"], "reasons": {"slow": 1}},
    },
    {
        "name": "tr_pace_is_announced_only_when_it_changes",
        "description": "A fast talker is announced once, and the agent returns to normal only when the "
        "moving average really leaves the fast range.",
        "locale": "tr",
        "seed": 5,
        "events": [
            started(0.0),
            ended(4.0),
            commit(4.4, TEXT_15_WORDS),
            started(10.0),
            ended(14.0),
            commit(14.4, TEXT_15_WORDS),
            started(20.0),
            ended(25.0),
            commit(25.4, TEXT_11_WORDS),
            started(30.0),
            ended(35.0),
            commit(35.4, TEXT_11_WORDS),
        ],
        "expect": {
            "paces": ["fast", "normal"],
            "reasons": {"fast": 1, "unchanged": 2, "normal": 1},
        },
    },
    {
        "name": "tr_pauses_do_not_look_like_slow_speech",
        "description": "9 words over 6 s of wall clock (1.5 words/s, 'slow') but 4 s of actual speech "
        "(2.25 words/s, normal): pauses between clauses are not slowness.",
        "locale": "tr",
        "seed": 5,
        "events": [
            started(0.0),
            ended(2.0),
            started(4.0),
            ended(6.0),
            commit(6.4, "yarın toplantıdan sonra size geri dönüş yapacağım hepinize teşekkürler"),
        ],
        "expect": {"paces": [], "reasons": {"unchanged": 1}},
    },
    {
        "name": "tr_one_word_turns_do_not_move_the_pace",
        "description": "A single 'evet' says nothing about tempo and must not trigger a pace hint.",
        "locale": "tr",
        "seed": 5,
        "events": [started(0.0), ended(1.2), commit(1.6, "evet")],
        "expect": {"paces": [], "reasons": {"no_measurement": 1}},
    },
    {
        "name": "tr_pace_mirroring_can_be_switched_off",
        "description": "The setting wins over a clearly fast talker.",
        "locale": "tr",
        "seed": 5,
        "settings": {"pace_mirroring_enabled": False},
        "events": [started(0.0), ended(4.0), commit(4.4, TEXT_15_WORDS)],
        "expect": {"paces": [], "reasons": {"disabled": 1}},
    },
    # ------------------------------------------------------------------ English
    {
        "name": "en_long_story_gets_sparse_backchannels",
        "description": "The same sparse rhythm in English.",
        "locale": "en",
        "seed": 7,
        "events": [
            started(0.0),
            clause(2.0, "so yesterday after work"),
            clause(4.0, "I went out with a friend"),
            clause(7.0, "and I ran into an old colleague"),
            clause(9.5, "we hadn't seen each other for years"),
            clause(12.0, "so we talked about the old days"),
            ended(12.5),
        ],
        "expect": {
            "counts": {"backchannel": 2},
            "functions": ["continue", "continue"],
            "reasons": {"too_early": 1, "cooldown": 2, "clause_boundary": 2},
        },
    },
    {
        "name": "en_question_never_gets_backchannel",
        "description": "Questions are recognised by their first word when the transcript has no '?'.",
        "locale": "en",
        "seed": 1,
        "events": [
            started(0.0),
            clause(4.5, "do you think it will rain tomorrow"),
            clause(10.5, "how should I tell her about this"),
            ended(11.0),
        ],
        "expect": {"counts": {"backchannel": 0}, "reasons": {"question": 2}},
    },
    {
        "name": "en_bad_news_gets_empathy",
        "description": "Empathy for heavy news, in English.",
        "locale": "en",
        "seed": 3,
        "events": [
            started(0.0),
            clause(4.0, "I had a really terrible day at work today"),
            ended(4.5),
        ],
        "expect": {"counts": {"backchannel": 1}, "functions": ["empathy"]},
    },
    {
        "name": "en_negated_and_look_alike_cues_are_not_bad_news",
        "description": "'wasn't bad at all', 'no problem' and 'hardware' must not trigger empathy.",
        "locale": "en",
        "seed": 3,
        "settings": {"backchannel_cooldown_s": 0.0},
        "events": [
            started(0.0),
            clause(4.0, "honestly it wasn't a bad day at all"),
            clause(8.0, "the delivery was late but no problem really"),
            clause(12.0, "I bought some new hardware for the office"),
            ended(12.5),
        ],
        "expect": {
            "counts": {"backchannel": 3},
            "functions": ["continue", "continue", "continue"],
            "reasons": {"negative_cue": 0},
        },
    },
    {
        "name": "en_negation_does_not_cross_a_comma",
        "description": "\"I'm not happy, I'm upset\": the negation belongs to the first clause only.",
        "locale": "en",
        "seed": 3,
        "events": [
            started(0.0),
            clause(4.0, "I'm not happy, I'm upset about the whole thing"),
            ended(4.5),
        ],
        "expect": {"counts": {"backchannel": 1}, "functions": ["empathy"]},
    },
    {
        "name": "en_filler_only_when_replies_are_slow",
        "description": "Latency-aware fillers work the same way in English.",
        "locale": "en",
        "seed": 4,
        "events": [
            latency(3.0, 2000),
            latency(9.0, 2100),
            started(12.0),
            ended(14.0),
            commit(14.4, "can you summarize tomorrow's meeting for me"),
        ],
        "expect": {"counts": {"filler": 1}, "reasons": {"slow_replies": 1}},
    },
    # ------------------------------------------------------------------ openers
    {
        "name": "tr_opener_on_a_cold_start",
        "description": "The first replies are the slowest, so the first substantive turn gets a "
        "short 'hmm' from memory even though no latency has been measured yet.",
        "locale": "tr",
        "seed": 4,
        "events": [
            started(0.0),
            ended(2.0),
            commit(2.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"opener": 1, "filler": 0}, "reasons": {"cold_start": 1}},
    },
    {
        "name": "tr_opener_never_on_two_turns_in_a_row",
        "description": "Used on every turn the opener would be a tic: a turn without one follows "
        "every opener, and then replies that are still slow earn the next one.",
        "locale": "tr",
        "seed": 4,
        "events": [
            latency(1.0, 1000),
            latency(2.0, 1100),
            started(5.0),
            ended(7.0),
            commit(7.4, "bana yarınki toplantıyı özetler misin"),
            started(12.0),
            ended(14.0),
            commit(14.4, "peki öbür gün neler var bakar mısın"),
            started(20.0),
            ended(22.0),
            commit(22.4, "onu da bir hafta sonrası için söyler misin"),
        ],
        "expect": {
            "counts": {"opener": 2, "filler": 0},
            "reasons": {"slow_enough": 2, "cooldown": 1},
        },
    },
    {
        "name": "tr_no_opener_when_replies_are_fast",
        "description": "A reply expected within 0.6 s needs no bridge.",
        "locale": "tr",
        "seed": 4,
        "settings": {"filler_enabled": False},
        "events": [
            latency(3.0, 300),
            latency(10.0, 350),
            started(14.0),
            ended(16.0),
            commit(16.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"opener": 0}, "reasons": {"fast_enough": 1}},
    },
    {
        "name": "tr_no_opener_for_a_bare_acknowledgement",
        "description": "'evet tamam olur peki' is not a question to think about.",
        "locale": "tr",
        "seed": 4,
        "settings": {"filler_enabled": False},
        "events": [
            started(0.0),
            ended(1.0),
            commit(1.4, "evet tamam olur peki"),
        ],
        "expect": {"counts": {"opener": 0}, "reasons": {"acknowledgement": 1}},
    },
    {
        "name": "tr_no_opener_for_a_very_short_turn",
        "description": "Two words are answered at once.",
        "locale": "tr",
        "seed": 4,
        "settings": {"filler_enabled": False},
        "events": [
            started(0.0),
            ended(0.8),
            commit(1.2, "saat kaç"),
        ],
        "expect": {"counts": {"opener": 0}, "reasons": {"short_turn": 1}},
    },
    {
        "name": "tr_no_opener_before_its_clips_are_rendered",
        "description": "A sound that cannot be played from memory yet is not decided, so that no "
        "turn is spent on it.",
        "locale": "tr",
        "seed": 4,
        "backchannel_audio_ready": False,
        "events": [
            started(0.0),
            ended(2.0),
            commit(2.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"opener": 0}, "reasons": {"clips_not_ready": 1}},
    },
    {
        "name": "tr_a_filler_replaces_the_opener_when_replies_are_very_slow",
        "description": "Above the filler trigger the spoken filler covers the wait, and the "
        "opener stays out of its way.",
        "locale": "tr",
        "seed": 4,
        "events": [
            latency(3.0, 2000),
            latency(10.0, 2200),
            started(14.0),
            ended(16.0),
            commit(16.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {
            "counts": {"filler": 1, "opener": 0},
            "reasons": {"slow_replies": 1, "filler_instead": 1},
        },
    },
    {
        "name": "tr_openers_can_be_switched_off",
        "description": "The setting wins on a cold start.",
        "locale": "tr",
        "seed": 4,
        "settings": {"opener_enabled": False},
        "events": [
            started(0.0),
            ended(2.0),
            commit(2.4, "bana yarınki toplantıyı özetler misin"),
        ],
        "expect": {"counts": {"opener": 0}, "reasons": {"disabled": 1}},
    },
    {
        "name": "en_opener_on_a_cold_start",
        "description": "The opener works the same way in English.",
        "locale": "en",
        "seed": 4,
        "events": [
            started(0.0),
            ended(2.0),
            commit(2.4, "can you summarize tomorrow's meeting for me"),
        ],
        "expect": {"counts": {"opener": 1}, "reasons": {"cold_start": 1}},
    },
    {
        "name": "en_stop_command_needs_no_spoken_ack",
        "description": "A standalone English request for silence gets no opener and drops the resume.",
        "locale": "en",
        "seed": 1,
        "events": [
            interrupted(0.0, "First let's go through this step together, and then"),
            started(0.1),
            ended(0.9),
            commit(1.0, "Stop, please."),
            started(2.0),
            ended(4.0),
            commit(4.1, "can you summarize tomorrow's meeting for me"),
        ],
        "expect": {"notes": [], "reasons": {"quiet_requested": 1, "cold_start": 1}},
    },
    {
        "name": "en_wait_without_a_spoken_ack",
        "description": "Hold on is a pause, but a question about the phrase is answered.",
        "locale": "en",
        "seed": 1,
        "events": [
            started(0.0),
            ended(1.0),
            commit(1.1, "Hold on a second."),
            started(3.0),
            ended(5.0),
            commit(5.1, "how do you say hold on a second in French"),
        ],
        "expect": {"counts": {"opener": 1}, "reasons": {"quiet_requested": 1, "cold_start": 1}},
    },
]


def _format(scenario: dict) -> str:
    """Pretty JSON with one event per line: diff-friendly and easy to read."""
    head = {k: v for k, v in scenario.items() if k not in {"events", "expect"}}
    parts = [json.dumps(head, ensure_ascii=False, indent=2).rstrip("}").rstrip().rstrip(",")]
    events = ",\n    ".join(json.dumps(e, ensure_ascii=False) for e in scenario["events"])
    expect = json.dumps(scenario["expect"], ensure_ascii=False, indent=2).replace("\n", "\n  ")
    parts.append(f',\n  "events": [\n    {events}\n  ],\n  "expect": {expect}\n}}\n')
    return "".join(parts)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    names = {s["name"] for s in SCENARIOS}
    assert len(names) == len(SCENARIOS), "duplicate scenario names"
    for scenario in SCENARIOS:
        text = _format(scenario)
        json.loads(text)  # must stay valid
        (OUT / f"{scenario['name']}.json").write_text(text, encoding="utf-8")
    print(f"wrote {len(SCENARIOS)} scenarios to {OUT}")


if __name__ == "__main__":
    main()
