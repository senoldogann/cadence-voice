# Putting the voice into your project

One class on the server, one script in the page, in Turkish or English. Two engines serve the same page and protocol:

| | `VoiceAgent.local(copy)` | `VoiceAgent(copy, work=...)` (also `VoiceAgent.gemini`) |
|---|---|---|
| Speech | Apple on-device dictation, Gemma 3 4B on MLX, Pocket TTS | Gemini Live speech to speech |
| Costs, sends | nothing; no key, no audio or text leaves the Mac | a `GEMINI_API_KEY`; the microphone audio goes to Google |
| Runs on | Apple silicon and macOS 26; tried on a 16 GB M4 | any machine with Python 3.11+ |
| Your `work` | not yet: it talks only | yes, with progress lines while it runs |
| Extra | `local` | `voice` |

```python
from cadence import VoiceAgent
from cadence.locales import voice_en  # or voice_tr, or a LiveCopy of your own

VoiceAgent.local(voice_en.COPY).run(port=8780)  # free and on this Mac: http://127.0.0.1:8780
```

The local engine takes its language from `copy.language_code` (Turkish or English; another raises `ValueError`) and what the small model is told from `copy.local`, a `LocalCopy`: `persona`, the `warmup` line its attention cache is primed with, the `note` that carries what the core noticed (`{notes}`), an optional `exact_answer` shortcut, and the `openers` it may start an answer with. A copy without `local` is refused rather than given Dot's persona. `VoiceAgent.local(copy, model=..., voice=...)` picks another MLX chat model or Pocket voice (Turkish `female_1`..`3`, `male_1`..`3`; English `alba` by default). The first start downloads gemma3 4B (3.4 GB) and the Pocket voice into the Hugging Face cache and compiles the dictation helper with `swiftc`. The first time a dictation language is used, macOS may download its speech model (Keyboard > Dictation in the system preferences). The English voice was measured once and an English conversation has not been tried with a real microphone ([EVALUATION.md](EVALUATION.md)). From a checkout: `python -m cadence.local --lang en --open`.

The rest of this page is about the Gemini engine unless it says otherwise; `mount`, the page script, `allowed_origins`, `authorize` and `authenticate` work the same for both.

Your project does the real work; Cadence does the talking: Gemini Live speech to speech, coughs and clicks that do not cut the voice (a local Silero speech gate), pauses to think that are not taken for the end of a turn (Smart Turn), a soft hand-over when the user cuts in and a seamless resume when it was only a "hı hı", listening sounds within a quarter second, short progress lines instead of silence while your work runs, and keeping out of talk that is not for it. The numbers behind each are in [LOCAL_VOICE.md](LOCAL_VOICE.md).

## Install

```bash
uv add --editable ../cadence-voice --extra voice               # a uv project next to this repository
pip install -e "../cadence-voice[voice]"                      # or with pip
pip install -e "../cadence-voice[local]"                      # the local engine (Apple silicon)
```

The `voice` extra is 16 packages, 117 MB installed (aiohttp, numpy, onnxruntime, python-dotenv). No LiveKit, torch or transformers. It needs `GEMINI_API_KEY` (a free-tier key works; on the free tier Google may use the audio to improve its products). The microphone audio goes to Google; by default nothing else does. The addressee judge is opt-in (off by default; it was right but usually too late to drop an answer, see [EVALUATION.md](EVALUATION.md)): only with `VoiceAgent(..., addressee_judge=True)`, or `CADENCE_ADDRESSEE_JUDGE=on` with `addressee_judge` left at its default `None`, do each line that opens with one word and a comma ("Emir, ...") and the last 4 lines of the conversation, your assistant's replies included (they can hold what your `work` returned: mail, calendar entries), also go as text to `gemini-3.5-flash-lite` on the same key.

Silero VAD ships in the package. Smart Turn (8.7 MB) is downloaded once into `~/.cache/cadence/` and checked against its pinned sha256; offline on the first run, Google's own end-of-turn detection is used instead. `CADENCE_SMART_TURN=/path/model.onnx` points to a copy of your own.

## 1. A standalone voice server

```python
from cadence import VoiceAgent


from cadence.locales import voice_en  # voice_tr: Dot in Turkish; or a LiveCopy of your own


async def work(request: str) -> str:
    return await my_app.answer(request)  # your database, agent or API


VoiceAgent(voice_en.COPY, work=work).run(port=8780)  # http://127.0.0.1:8780 has a ready page
```

## 2. Inside an aiohttp app you already run

```python
app = web.Application()
VoiceAgent(copy, work=work).mount(
    app, "/voice"
)  # /voice/ws, /voice/static/cadence-voice.js, /voice/
```

## 3. In your own page

```html
<script src="/voice/static/cadence-voice.js"></script>
<script>
  const voice = CadenceVoice({
    onState: (state) => { /* 'listening', 'thinking', 'speaking' */ },
    onCaption: (who, text, final) => { /* who: 'user' or 'agent' */ },
    onLevel: (level) => { /* 0..1 every 100 ms: a meter or a mouth */ },
    onClose: () => voice.stop(),
  });
  button.onclick = () => voice.start();   // must be a user gesture: the browser asks for the mic
  // voice.setVoice('Charon')  a new session in another voice;  voice.stop()  ends it
</script>
```

The script finds its socket next to itself (`/voice/static/…` → `/voice/ws`); pass `url: 'wss://…/ws'` when the page is served elsewhere. `start()` can be tried again after a failure (a denied microphone); `stop()` works at any time, also while the browser still asks for the microphone.

## Who may connect

- A page of the voice server itself, when it is reached as `127.0.0.1`, `localhost` or `[::1]`.
- A page of an exact origin you list: `VoiceAgent(copy, allowed_origins=("https://app.example.com",))`. That includes your own site when it is served under a real name. A listed site may also load the client, its worklets and its sounds (CORS on `/static`).
- A client without an `Origin` header (a script) only from the same machine. Behind a reverse proxy on the same machine every client looks local, so there `authorize` is not optional.
- On top of these, your own check: `VoiceAgent(copy, authorize=check)` with `def check(request) -> bool` (sync or async) that reads your session cookie or a token; `False` answers 401. Put one in front of any server that is reachable from other machines: every session spends your Gemini key and can call `work`.

A working example, a web shop that looks orders up, is in [`examples/embed/`](../examples/embed/): `uv run python examples/embed/app.py`, then open http://127.0.0.1:8790.

## A ticket in the first frame

`authorize` runs on the HTTP request, before the upgrade. A secret that must not show up in a proxy log, a history entry or a diagnostic (a one-time session ticket) does not belong in the URL. Put it in the socket's first text frame instead. Without `authenticate` and without `firstMessage`, nothing here changes.

Dot (`POST /api/voice/sessions`) hands the page a ticket of 32 random bytes, good for one connection and 30 seconds, and keeps only its hash. The page sends that ticket as the first WebSocket frame. The daemon compares it in constant time and only then starts Cadence. The ticket is never a query parameter.

```javascript
const voice = CadenceVoice({
  url: `ws://${location.host}/api/voice/live`, // the ticket must never be a query parameter
  firstMessage: async () => {
    const issued = await fetch("/api/voice/sessions", {
      method: "POST",
      headers: { Authorization: `Bearer ${apiToken}`, "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: threadId }),
    }).then((response) => response.json());
    return issued.ticket; // a new socket (setVoice) asks again; a one-time ticket has to be fresh
  },
});
button.onclick = () => voice.start();
```

`firstMessage` is sent immediately after `open`, before the client's `hello` and before any microphone frame. Audio cannot go out while the function is still running. If it throws, or returns anything but a string, `start()` rejects and nothing is sent. If the server closes before the session is up, `start()` rejects with `the voice server closed the session` (`onClose` does not fire). A close after the session is up is `onClose`, as before. `stop()` during the wait sends nothing.

```python
import hashlib
import hmac


async def authenticate(first_message: str) -> bool:
    # only True accepts; False or an exception closes the socket with 1008
    digest = hashlib.sha256(first_message.encode()).digest()
    return hmac.compare_digest(digest, expected_hash)


VoiceAgent(copy, work=work, authenticate=authenticate).run()  # auth_timeout=5 (seconds) by default
```

The check runs after the upgrade and before the session exists. The first frame is consumed by it: it is not audio and it is not a control message (a ticket that happens to be JSON `say` does not speak). A binary frame, no frame within `auth_timeout` (5 seconds), a return other than `True`, or a raised error closes with 1008 and does not start the pipeline. A client that disconnects before the frame arrives does not start it either. The frame is not logged and not written into the close reason. Bound the size in your own check (Dot uses 256 bytes) and compare in constant time. `authenticate` may be sync or async; the timeout covers waiting for the frame, not your check.

On a transport of your own, do the same before `conversation()`: read one text frame, call your check, and do not pass that frame to `feed_mic` or `handle_control`. On an aiohttp socket, `authenticate_connection(ws, authenticate)` from `cadence.local.server` is that step (it closes with 1008 and returns `False` when the check does not accept).

## Your work handler

```python
async def work(request: str, on_status) -> str:
    await on_status("reading the inbox")  # optional: the voice says it in its own words
    ...
    return "two new mails, one from the bank"
```

- `request` is the task in the user's words, as the model understood it.
- Progress lines are timed by silence, not the clock: a line goes once neither the voice nor the user has spoken for 0.6 s (`CADENCE_WORK_QUIET_S`), never while the user talks. The first line is the request itself; after it, your newest `on_status` line (a newer one replaces one not told yet). With no news, a `LiveCopy.work_waiting` line after 2.5, then 5, then 10 s of quiet, three such lines a task at most. Your `on_status` lines are never capped: one sent late in a long task is still spoken. A line the model has not spoken gets one retry, then nothing until the voice is heard again. The page plays a "hmm" after 1.3 s of quiet while the task runs (two at most, 2.5 s apart; it was 2.5 s and 8 s before 2026-12-05, when the bench's simulation of the page showed that it never shortened a silence).
- If the user hangs up, the handler's task is cancelled: clean up in `finally`.
- If it raises, the model hears `work_failed` and says so; the session goes on.
- One task at a time: a second call while one runs is answered with `work_busy`.

## Who it is and how it talks

Everything the model is told lives in a `LiveCopy`. `voice_tr.COPY` is Dot in Turkish (the tuned one); `voice_en.COPY` is a neutral English start. Change what you need:

```python
import dataclasses
from cadence.locales import voice_en

copy = dataclasses.replace(
    voice_en.COPY,
    persona="You are the voice of Acme's help desk. ...",
    tool_name="ask_acme",
    tool_description="Look up orders, invoices and stock. Returns the answer.",
)
VoiceAgent(copy, work=work, voices=("Kore", "Charon"), voice="Kore")
```

`persona` is what Gemini Live is told. The local engine is told `copy.local` instead, a shorter persona written for a 4B model, so a product on `VoiceAgent.local` replaces that one too: `local=dataclasses.replace(voice_en.LOCAL, persona="You are the voice of Acme's help desk. Answer in one to three short sentences. ...")`. Replacing only `persona` leaves the local engine speaking as the stock assistant of the copy you started from (Dot, if that was `voice_tr.COPY`).

`LiveCopy` checks itself when it is made: the progress and note lines must keep their `{request}`, `{status}` and `{heard}` placeholders, and the tool name must be an identifier.

## Other options

| `VoiceAgent(...)` | Default | Meaning |
|---|---|---|
| `copy` | required | persona, language, tool name and every line the model sees (`LiveCopy`) |
| `work` | `None` | your handler; `None` is talk only |
| `voices` / `voice` | `("Kore", "Charon")` / `None` | the voices a page may pick, and the default (Gemini's own when `None`) |
| `model` | `gemini-4-live` | the Gemini Live model |
| `smart_turn` | `True` | Smart Turn decides when the user is done; `False` leaves it to Google |
| `api_key` | `GEMINI_API_KEY` | the Gemini key |
| `allowed_origins` | `()` | exact origins of other sites that may connect and load the client |
| `authorize` | `None` | your own check of each session request, before the upgrade |
| `authenticate` | `None` | opt-in: check of the socket's first text frame; only `True` starts a session, anything else closes with 1008. Unset, the first frame is handled as it is today |
| `auth_timeout` | `5` | seconds to wait for that frame |
| `addressee_judge` | `None` | opt-in: a Google text model judges whom a "Name, ..." line is for and drops the answer to side talk; sends those lines and the last 4 lines as text. `None` reads `CADENCE_ADDRESSEE_JUDGE` (off unless `on`); an explicit `True` or `False` wins over the environment |

For a transport of your own (not aiohttp), `await agent.load()` once (Smart Turn), then `agent.conversation(send_bytes, send_text, voice)` returns one session: feed it the page's frames with `feed_mic` and its control messages with `handle_control` from `cadence.local.server`. When the first frame is a ticket, accept it before `conversation()` (see above); that frame is not a microphone frame and not a control message.

## Listening sounds per language

The client holds no language. The words it weighs before a "hı hı" or a "hmm" (question words, the assistant's name, a call to someone else in the room) are `LiveCopy.listening`, sent to the page when a session starts. `Listening.addresses_other` is the server's stricter rule: a line opening with one of its words (Turkish: "oğlum", "kızım", "anne", "baba", ...), asking no question and never naming the assistant is surely for someone else, and its answer is dropped unless the model asked for work on it; empty (the English default) drops nothing. For calls by name ("Emir, gel bak, ..."), which no word list can tell from an opener ("Anladım, ...") since many names are words, the server asks a fast text model: `LiveCopy.addressee_prompt` is its instruction (`voice_tr` and `voice_en` have one; empty turns it off for your copy; `{name}` in it becomes your `Listening.names`), and `addressee_frame`, `addressee_no_context` and `addressee_labels` word the turn it reads; `gemini-3.5-flash-lite` on the same `GEMINI_API_KEY` by default (`CADENCE_ADDRESSEE_MODEL`). It is asked about a line that opens with one word and a comma that is not the assistant's name (give it in `Listening.names`, or "Aria, ..." lines are judged too), once the line has three words after it or the user is done (with Smart Turn: the hand-over; with Google's turn-taking, which shows no hand-over: once no new transcript piece came for 200 ms, so a short call like "Emir, gel bak" is judged too; a line still growing at the answer's first audio is not asked about then, since no verdict could be in time), and again when the line grew since, up to 3 requests a line. It drops an answer only when the verdict "someone else" is on the whole line and is in by the answer's first audio, which waits 150 ms at most; through the real bridge on the free tier that was 3 of 8 verdicts one night; in a re-run after the whole-line re-asks 3 of 9 verdicts were in time, all on lines for the assistant, and 0 of the 5 "someone else" verdicts (docs/EVALUATION.md): today it is right, but usually too late to drop anything. A line that names the assistant anywhere ("Emir, bir saniye bekle. Dot, saat kaç?") is never dropped, nor is one that opens with a word shaped like the assistant's name (the same consonants in the same order, a letter more or less: for "dot", "Bat," or "Dut,"); that skips some real calls too ("Tuba, ...", "Dede, ...", "Bade, ..." are never judged, so they are answered), which errs toward answering. Words that arrive while the assistant speaks are the late transcript of the line it answers and are not judged. `VoiceAgent(..., addressee_judge=False)` turns it off and `True` on, whatever the environment says; with the default `None`, `CADENCE_ADDRESSEE_JUDGE=on` turns it on and unset or anything else leaves it off; the log shows each verdict and its latency. `voice_tr.LISTENING` is tuned on Turkish; `voice_en.LISTENING` only knows English question words, so give it your assistant's name: `dataclasses.replace(copy, listening=dataclasses.replace(voice_en.LISTENING, names=("aria",)))`. The server's own rules are fields of `Listening` too, each empty (off) unless a language fills it: `stop_request`, `pause_request` and `resume_request` (a whole standalone line such as "Stop.", "Hold on a second.", "Go on."), `continuers` (one to three such words alone leave a playing answer playing: "yeah", "uh-huh"), and for side talk `room_followup_pattern`, `physical_request` and `reported_speech`. `voice_tr.LISTENING` fills all of them; `voice_en.LISTENING` fills the stop, pause, resume and continuer rules and leaves the side-talk rules off. The recorded sounds themselves are the Turkish clips in `static/acks/` ("hmm" works in any language, "hı hı" mostly does); English clips are not made yet.

## Verified

- `make check`: ruff, mypy strict, every test (this API's own in `tests/test_voice_agent.py`; the browser client's life cycle in Node with a fake browser in `tests/test_local_client.py`: a denied microphone and a retry, stop while the browser asks, two starts at once, voices), the scenario replays.
- In a clean virtualenv with only the `voice` extra: the package imports, Silero runs, Smart Turn downloads, matches its sha256 and runs.
- Smart Turn's numpy features match transformers' to 5e-6 (`tests/test_local_whisper_features.py`); the bundled Silero gives the same probabilities as the LiveKit plugin's (max difference 0 on 124 windows).
- The Dot page (`make voice-gemini`) runs on this API and opened a real Gemini Live session. A real microphone conversation on the refactored page has not been tested yet.
