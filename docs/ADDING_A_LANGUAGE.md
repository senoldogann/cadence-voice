# Adding a language

A language is one file in `src/cadence/locales/` that builds a `Locale`. Nothing else in the code base mentions a language: not the phrases, not the prompts, not even the text of a tool description or an error handed to the model.

## 1. Create the locale

Copy `en.py` to `<code>.py` (ISO 639-1 code, for example `de.py`) and fill in:

| Field | What to write |
|---|---|
| `code`, `name` | `"de"`, `"Deutsch"`. The code is also sent to the STT and TTS engines. |
| `markers` | Phrases per function: `CONTINUE` ("mm-hmm"), `EMPATHY`, `INTEREST`, `THINKING` ("let me see"), `TAKEOVER` ("sorry, can I jump in"). Every function needs at least one phrase; use 4 to 7 so that the picker can avoid repeating itself. Keep backchannels short and unambiguous. |
| `persona` | The system prompt, written *in that language*, for spoken output: short first sentence, no markdown, numbers as spoken, honesty rules, "never write the acknowledgement sounds yourself". |
| `greeting_instruction`, `takeover_instruction` | Instructions to the model, in the language. |
| `bot_tool_description`, `bot_unavailable_instruction` | What the model reads about the `ask_bot` tool, and the tool result when the bot system cannot be reached. |
| `probe_phrase` | A sentence of ordinary words in the language. `cadence-doctor --live` speaks it through the TTS and expects the STT to hear it back, which proves the providers handle the language. |
| `resume_instruction` | Must contain the `{text}` slot for what was said before the cut. |
| `pace_hints`, `pace_fast_wps`, `pace_slow_wps` | One hint per `Pace`; thresholds in words per second of speech without pauses. Start from published speech-rate figures and tune on recordings. |
| `question_words`, `question_phrases`, `question_particles`, `question_starters` | How a question is recognised when the transcript has no question mark: whole tokens anywhere (`question_words`), multi-word openers (`question_phrases`), particles among the last two tokens (`question_particles`, for languages like Turkish or Japanese), or the first word (`question_starters`, for languages like English). |
| `negative_stems`, `negative_words`, `positive_stems`, `positive_words` | Bad and good news. Stems are token **prefixes** (inflected languages change word endings); use whole `*_words` for short stems that would collide with unrelated words (`hasta` / `hastane`, `bad` / `badge`). |
| `negators`, `negator_endings`, `privative_endings` | What cancels a cue: a negating word (`değil`, `not`), a negating ending on a neighbour (`n't`), or a privative ending on the cue itself (`sorun` + `suz`). Without these, "no problem" would earn an empathetic "oh no". |
| `negation_before`, `negation_after` | How many tokens before and after a cue a negator may stand. Direction is a property of the language: English negates before (`not tired`: 3 / 0), Turkish after, often across a noun (`kötü bir şey değil`: 0 / 4). A window never crosses a comma. Measure on labelled sentences before changing them: too small misses negations, too large swallows real feelings. |
| `question_starter_exceptions` | Words that, right after a question starter, make the clause an exclamation (`ne yazık ki`, `ne güzel`). |
| `acknowledgements` | The words that make up a bare "yes" or "okay". A turn made only of these never gets a filler. |
| `lowercase` | Only if `str.lower` is wrong for the language (Turkish needs its own; see `tr.py`). |

`Locale` validates itself: a missing function, a missing pace hint or a resume instruction without `{text}` raises at import time.

## 2. Register it

Add it to the registry in `locales/__init__.py`:

```python
from .de import GERMAN

_REGISTRY = {locale.code: locale for locale in (TURKISH, ENGLISH, GERMAN)}
```

Plug-ins can call `register_locale(...)` instead.

## 3. Pin it with scenarios

Add at least these to `tools/generate_scenarios.py` for the new locale, then run `make scenarios` and `make check`:

- a long story with sparse backchannels;
- a question that must not get a backchannel (with and without a question mark, and split over two segments);
- bad news answered with empathy, and negated or look-alike words that must *not* be;
- a filler only when replies are slow.

Add the code to `test_locales.py` parametrisation for the built-in completeness test.

## 4. Check the speech services

Confirm that your STT model and TTS voice support the language and that the voice sounds natural for the phrases you chose (`CADENCE_TTS_VOICE`). LiveKit's local turn detector must also list the language; `livekit.local_inference.EOT_THRESHOLDS` shows which ones it knows.
