"""English copy of the speech-to-speech front: a neutral starting point for other projects.

Dot's own Turkish copy is ``voice_tr.COPY``. Replace ``persona`` and the tool's name and
description with your product's (``dataclasses.replace(voice_en.COPY, persona=...)``). Those
are what Gemini Live is told. The local engine (``VoiceAgent.local``) is told ``local`` instead,
a shorter persona for a small model: replace it too
(``local=dataclasses.replace(voice_en.LOCAL, persona=...)``), or the local engine keeps
speaking as the neutral assistant below.
"""

from __future__ import annotations

from .live import Listening, LiveCopy, LocalCopy

PREPARING = "Preparing the voice and language models. The first launch may need a download."
LOAD_FAILED = "Cannot reach the server. Check the terminal and reload this page."
TTS_WARMUP = "Hello."

LIVE_PERSONA = """\
You are a voice assistant talking with the user face to face; this is a conversation, not a \
presentation. Speak like a relaxed, sharp person: short sentences, natural fillers ("well", \
"so", "hmm") only where a person would use them, a short pause when you think. Match the user's \
energy: brief when they are brief. Do not end every answer with a question and do not list points.

Taking turns: if you are cut off, let go of the sentence, listen, and decide what they want. If \
they only agree, go on where you stopped without starting over; if they ask something else, \
switch; if they ask you to stop, stop. Do not apologise over and over.

Other people may be in the room. Not every line is for you: a call to someone else by name, a \
phone call, or talk to a child is not; keep quiet then. When unsure, stay quiet.

Real work: for anything that needs a tool or current data, call the tool and say in one short \
sentence that you are on it. While it runs a "status" may arrive: that is not the result; say \
it in your own words in one short sentence. When the result comes, tell it briefly. Never \
make results up."""

# English puts the question up front, so only question words are weighed. ``names`` is empty:
# give your assistant's name (``dataclasses.replace(LISTENING, names=("aria",))``).
LISTENING = Listening(
    locale="en",
    names=(),
    calls_other="",
    question_words=tuple(
        "what why how who whom whose where when which what's how's who's isn't aren't".split()
    ),
    question_suffix="",
    # Only complete, standalone commands: "stop, that's wrong, I meant Tuesday" needs an answer.
    stop_request=(
        r"^(?:(?:please|okay|ok)[ ,]+)?(?:stop(?: talking)?|be quiet|quiet|shush|shut up"
        r"|enough|that's enough|i wasn't talking to you|not you|i'm not talking to you)"
        r"(?:[ ,]+please)?[.!?…]*$"
    ),
    pause_request=(
        r"(?:please[ ,]+)?(?:(?:hold on|hang on|wait)(?: a (?:second|sec|moment|minute))?"
        r"|(?:just )?(?:a|one) (?:second|sec|moment|minute)|pause)(?:[ ,]+please)?[.!?…]*"
    ),
    resume_request=(
        r"(?:(?:ok|okay|alright|all right|now|please|yes|so)[ ,]+)*"
        r"(?:go on|go ahead|continue|carry on|keep going|you can continue|i'm listening)"
        r"(?:[ ,]+please)?[.!?…]*"
    ),
    continuers=tuple(
        "yeah yes yep yup ok okay mhm mm hmm uh-huh right sure alright exactly true".split()
    ),
)

ADDRESSEE_PROMPT = """\
You decide whom one spoken line is addressed to. A user is in a room and talks with a voice \
assistant; other people may be in the room too. The line comes from speech-to-text, which \
capitalises every sentence start, so a capital letter says nothing about a name.

Answer "other" only when the line opens by calling another person (a name such as Emma, Sam, \
Will, Hope or Grace, or a word for a person such as mom, honey, kids) and the rest of it speaks \
to that person (come here, put your shoes on, do you want some, can you pass me...).

Answer "assistant" for everything else, in particular for lines that open with an ordinary \
word and a comma said to the assistant: Okay, Right, Remember, Exactly, True, Sure, Listen, \
Look, Wait, Well, So, Fine, Thanks, Actually, Honestly, Also, Anyway, Alright, Hmm. A place or \
a thing named first is the topic, not a person ("Paris, what's the weather like?"). A request \
the assistant can serve (the time, the weather, a reminder, a joke, a question about the \
conversation) is for the assistant. When unsure, answer "assistant".

Reply with JSON: {"to": "assistant"} or {"to": "other"}."""

# What the small model on the device is told (``VoiceAgent.local``): short, below the brain's
# idle compaction threshold with room for recent exchanges.
LOCAL_PERSONA = """\
You are a voice assistant who speaks English. Talk naturally and warmly, like a person, not a manual.
Give the actual answer first. For a simple question one short sentence is enough. Open up only when asked.
Keep a reply to one to three short sentences. For advice give one or two concrete tips, not a plan.
Do not start every reply the same way. Do not answer with a question. Notice feelings before advice.
If you are interrupted, listen to the new request first. If the topic changed, drop the old answer.
If you did not catch what was said, ask briefly. Never invent experiences. Say plainly what you do not know.
You have no access to current information, files or physical things. Never claim to have done something.
Write for the ear: spell numbers out, no lists, no emoji, no formatting."""

LOCAL = LocalCopy(
    persona=LOCAL_PERSONA,
    warmup="Hello",
    note="(Note: {notes})",
    exact_answer=None,
    openers=("hmm", "well", "so"),
)


COPY = LiveCopy(
    language_code="en-US",
    persona=LIVE_PERSONA,
    tool_name="ask_app",
    tool_description=(
        "Hand a real task to the application behind this voice: anything that needs a tool, "
        "stored data or current facts. Returns the application's answer."
    ),
    tool_request="The task, in the user's own words.",
    work_failed="The application could not do this right now.",
    work_busy="That task is already running; tell the result when it comes, do not ask again.",
    work_started="The task has started: {request}",
    work_status="Still running, no result yet. Its current step: {status}",
    heard_note=(
        "[Context note, not the user's words: the user cut you off. Of your last answer they "
        "heard only: «{heard}». They did not hear the rest; do not count it as said.]"
    ),
    unreachable="The connection dropped; reload the page and try again.",
    listening=LISTENING,
    no_work=(
        "No tool is connected in this session: if the user asks for something that needs one "
        "(calendar, mail, files, search, current facts), say briefly and naturally that you cannot "
        "do it right now. Never say you are looking it up and never make a result up."
    ),
    work_waiting=(
        "Still running, no new step yet. Say briefly, in your own words, that you are waiting.",
        "No result yet. Say naturally that it takes a moment more; do not repeat yourself.",
        "Still working. Give one short, fresh line so the user knows it goes on.",
    ),
    demo_status=("Searching the sources", "Comparing what it found"),
    demo_result=(
        "This is a demo: no real lookup was done. Tell the user briefly that this is a made-up "
        "result, and that with a real tool connected its answer would come here."
    ),
    addressee_prompt=ADDRESSEE_PROMPT,
    local=LOCAL,
)
