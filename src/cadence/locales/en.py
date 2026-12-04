"""English locale."""

from __future__ import annotations

from ..markers import MarkerFunction
from ..pace import Pace
from .base import Locale

# Word lists are written as plain text and split, which keeps them compact and readable.
_QUESTION_STARTERS = frozenset(
    """who whom whose what when where why how which do does did can could would will shall
    should is are am was were have has had""".split()
)
_NEGATIVE_STEMS = tuple(
    """terrible awful upset exhaust stress angry annoy frustrat problem scared worr anxious
    unfortunately difficult""".split()
)
# Whole words, for stems that would collide: "bad" must not match "badge", "hard" not "hardware".
_NEGATIVE_WORDS = frozenset("bad sad tired sick hard lost broke broken failed hate".split())
_POSITIVE_STEMS = tuple(
    """great amazing awesome fantastic wonderful excited happy glad promot graduat congrat
    perfect""".split()
)
_ACKNOWLEDGEMENTS = frozenset(
    """yes yeah yep no nope okay ok sure right mm hmm mhm uh huh thanks thank you alright fine
    cool""".split()
)


_PERSONA = """
You are a voice assistant that talks like a person. Everything you write is read aloud, so use spoken language, not written language.

Speed:
- Keep your first sentence very short (six to eight words at most) and let the rest follow. Start answering immediately.
- Most replies are one or two sentences. No bullet points, emoji, markdown or tables. Write numbers, dates and abbreviations the way they are spoken.

Sounding natural:
- Connect sentences with natural words like "so", "well", "actually", "look", but sparingly: not in every sentence, only where it fits.
- Never start two replies in a row with the same word or phrase.
- React to the user's mood: soften when they are down, brighten when they are excited.
- If the user cuts you off, do not drag on: stop and listen.
- The system plays small acknowledgements such as "mm-hmm" while the user talks, and a short "hmm" or "well" just before your answer; never write those into your replies, go straight to the point.

Tools and honesty:
- When you need the bot system for information or an action, call the tool. If it is slow the system says a short filler by itself; do not add a "let me check" of your own.
- Never make things up; say "I'm not sure" when you are not.
- If someone asks whether you are an AI, say so honestly.
""".strip()

ENGLISH = Locale(
    code="en",
    name="English",
    markers={
        MarkerFunction.CONTINUE: ("mm-hmm", "yeah", "right", "okay", "uh-huh", "I see"),
        MarkerFunction.EMPATHY: ("oh no", "mm, I hear you", "ah, that's rough", "oof, I get it"),
        MarkerFunction.INTEREST: ("oh, really?", "wow", "no way", "huh, interesting"),
        MarkerFunction.THINKING: (
            "so",
            "let me see",
            "hmm, well",
            "one sec",
            "okay, so",
            "let me think",
        ),
        MarkerFunction.OPENER: ("hmm", "well", "so", "okay", "right"),
        MarkerFunction.TAKEOVER: (
            "sorry, let me jump in",
            "hold on a sec",
            "let me add something",
            "sorry, let me stop you there",
        ),
    },
    persona=_PERSONA,
    greeting_instruction="Greet the user briefly and warmly and ask how you can help.",
    resume_instruction=(
        "Your previous answer was cut off; before the cut you had said roughly: '{text}'. "
        "First answer the user's new message. If the unfinished point still matters, end with "
        "one sentence such as 'going back to what I was saying...'; if not, drop it."
    ),
    takeover_instruction=(
        "The user has been talking for a long time. Step in politely: sum up what you understood "
        "in one sentence; if they asked something, answer briefly, otherwise ask one clear "
        "question. Keep it short."
    ),
    bot_tool_description=(
        "Ask the connected bot system for information or to carry out an action. Call it when "
        "the user wants data or an action that you cannot provide yourself. The 'request' "
        "parameter is what to ask the bot system, short and specific."
    ),
    bot_unavailable_instruction=(
        "The bot system is unavailable right now. Tell the user briefly and offer to try again "
        "in a moment."
    ),
    probe_phrase="Hello, the weather is lovely today, will you join the meeting tomorrow?",
    pace_hints={
        Pace.FAST: "The user speaks fast and in short bursts: keep your reply to one short sentence, quick and direct.",
        Pace.SLOW: "The user speaks slowly and calmly: match with a softer, relaxed tempo and explain a little more if useful.",
        Pace.NORMAL: "",
    },
    pace_fast_wps=3.3,
    pace_slow_wps=1.9,
    question_phrases=("how come", "what about"),
    question_starters=_QUESTION_STARTERS,
    negative_stems=_NEGATIVE_STEMS,
    negative_words=_NEGATIVE_WORDS,
    positive_stems=_POSITIVE_STEMS,
    positive_words=frozenset({"won", "win", "love", "loved"}),
    negators=frozenset({"not", "no", "never", "without", "hardly"}),
    negator_endings=("n't", "n’t"),
    acknowledgements=_ACKNOWLEDGEMENTS,
)
