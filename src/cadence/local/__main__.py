"""``python -m cadence.local``: talk to Dot by voice, everything on this Mac.

    python -m cadence.local --open        # the whole loop; opens the page in your browser

The loop: microphone -> Silero speech detector -> Apple on-device dictation -> Cadence core ->
an on-device model (MLX by default) -> Pocket TTS Turkish -> speaker.
No key and no cloud service is needed. The test modes (``--stt none --tts tone``) keep the
transport and the interruption path measurable without any engine.
"""

from __future__ import annotations

import argparse
import errno
import logging
import socket
import webbrowser
from collections.abc import AsyncIterator

from aiohttp import web

from ..locales import voice_tr
from .brains import Brain, DotBrain, OllamaBrain, RoutedBrain
from .clips import ClipBank
from .conversation import Conversation, marker_phrases
from .engines import SpeechToText, TextToSpeech
from .mlx_brain import DEFAULT_REPO, MlxBrain, MlxEngine, MlxRuntime
from .server import build_app, default_detector
from .session import Session
from .testing import ToneSynth
from .turn_end import SmartTurn, fetch_model


class SharedVoice:
    """Lend synthesis to a connection. Only the server warms and closes the shared engine."""

    def __init__(self, engine: TextToSpeech) -> None:
        self._engine = engine

    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        return self._engine.synthesize(text)

    async def keep_warm(self) -> None:
        keep = getattr(self._engine, "keep_warm", None)
        if keep is not None:
            await keep()


def build_tts(name: str, voice: str) -> TextToSpeech:
    """The mouth. ``pocket`` is the default: open weights, no key."""
    if name == "pocket":
        from .pocket import PocketTurkishTTS

        return PocketTurkishTTS(voice)
    if name == "cartesia":
        from dotenv import load_dotenv

        from .cloud_tts import CartesiaTTS, voice_id

        load_dotenv(".env")  # LiveKit project keys: the text of every reply goes to the cloud
        return CartesiaTTS(voice=voice_id(voice))
    if name == "apple":
        from .apple import AppleTextToSpeech

        return AppleTextToSpeech()
    return ToneSynth()


def build_front(name: str, model: str | None) -> Brain:
    """The fast model that answers chat: a cloud model (best talker), or one on this Mac."""
    if name == "livekit":
        from dotenv import load_dotenv

        from .cloud_brain import DEFAULT_MODEL, LiveKitBrain

        load_dotenv(".env")  # LiveKit project keys: the words of the conversation go to the cloud
        return LiveKitBrain(model or DEFAULT_MODEL)
    if name == "ollama":
        return OllamaBrain(model or "gemma3:4b")
    return MlxBrain(MlxEngine(model or DEFAULT_REPO), copy=voice_tr.LOCAL)


def build_brain(name: str, front: str, model: str | None) -> Brain:
    if name == "dot":
        return DotBrain()
    if name == "front":
        return build_front(front, model)
    return RoutedBrain(build_front(front, model), DotBrain())


def port_in_use_message(port: int) -> str:
    return (
        f"Port {port} is already in use (another voice server?). "
        f"Stop it, or start this one on another port: --port {port + 1}"
    )


def check_port(port: int) -> None:
    """Stop with a plain message, before any key prompt, when ``port`` cannot be served."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as aiohttp binds
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise SystemExit(port_in_use_message(port)) from None
            raise


def serve(app: web.Application, port: int) -> None:
    try:
        web.run_app(app, host="127.0.0.1", port=port, print=None)
    except OSError as error:  # taken between check_port and here
        if error.errno == errno.EADDRINUSE:
            raise SystemExit(port_in_use_message(port)) from None
        raise


def run_gemini(
    port: int,
    voice: str | None,
    open_page: bool,
    to_dot: bool,
    demo: bool = False,
    test_controls: bool = False,
    addressee_judge: bool | None = None,
) -> None:
    """The same page, bridged to Gemini Live: talk only; with ``to_dot`` real work goes to a Dot
    daemon, with ``demo`` to a fake 6 s lookup. ``addressee_judge=True`` turns the opt-in
    addressee judge on; None leaves it to ``CADENCE_ADDRESSEE_JUDGE`` (off unless ``on``). A
    missing key is asked for on the terminal."""
    from dotenv import load_dotenv

    from ..voice import VoiceAgent
    from .demo import demo_work
    from .gemini_live import WorkHandler
    from .keys import ensure_gemini_key

    load_dotenv(".env")
    ensure_gemini_key()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    dot = DotBrain() if to_dot else None
    # when the user hangs up mid-task, cancelling work closes the run on Dot's side too
    work: WorkHandler | None = dot.work if dot else None
    demo_on = demo and work is None
    if demo_on:
        work = demo_work(voice_tr.COPY)
    agent = VoiceAgent(voice_tr.COPY, work=work, voice=voice, addressee_judge=addressee_judge)
    app = agent.app(test_controls=test_controls)
    url = f"http://127.0.0.1:{port}"

    async def announce(_: web.Application) -> None:
        print(f"Voice (Gemini Live) is on {url}. Ctrl+C stops it.", flush=True)
        if demo_on:
            print(
                "Demo tool is on: ask it to look something up and a fake 6 s lookup answers "
                "(nothing real is done).",
                flush=True,
            )
        if open_page:
            webbrowser.open(url)

    async def close_dot(_: web.Application) -> None:
        if dot is not None:
            await dot.aclose()

    app.on_startup.append(announce)
    app.on_cleanup.append(close_dot)
    serve(app, port)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--open", action="store_true", help="open the voice page in the browser")
    parser.add_argument("--stt", choices=["apple", "none"], default="apple")
    parser.add_argument("--tts", choices=["pocket", "cartesia", "apple", "tone"], default="pocket")
    parser.add_argument(
        "--voice",
        default="female_1",
        help="Pocket: female_1..3, male_1..3; Cartesia: leyla (female), taylan (male)",
    )
    parser.add_argument(
        "--brain",
        choices=["routed", "front", "dot"],
        default="front",
        help="front: talk only; routed: chat to the fast model, real work to a Dot daemon "
        "on this machine; dot: everything to Dot",
    )
    parser.add_argument(
        "--front",
        choices=["livekit", "mlx", "ollama"],
        default="mlx",
        help="livekit: cloud model (talks best); mlx / ollama: a small model on this Mac",
    )
    parser.add_argument(
        "--cloud",
        action="store_true",
        help="best quality: cloud front model and Cartesia voice (words leave this Mac)",
    )
    parser.add_argument(
        "--model", default=None, help="model of the fast front (repo or Ollama tag)"
    )
    parser.add_argument(
        "--test-controls",
        action="store_true",
        help="let a client trigger speech with a 'say' message (benchmarks and tests only)",
    )
    parser.add_argument(
        "--gemini",
        action="store_true",
        help="speech to speech with Gemini Live (free tier key in .env; mic audio leaves this Mac)",
    )
    parser.add_argument(
        "--gemini-voice", default=None, help="a Gemini preset voice (Kore, Charon, ...)"
    )
    parser.add_argument(
        "--demo-work",
        action="store_true",
        help="with --gemini: a fake 6 s lookup tool, to hear the progress lines and the hand-back",
    )
    parser.add_argument(
        "--addressee-judge",
        action="store_true",
        help="with --gemini: ask a Google text model whom a 'Name, ...' line is for (off by "
        "default; sends those lines and the last 4 lines as text; or CADENCE_ADDRESSEE_JUDGE=on)",
    )
    args = parser.parse_args()
    check_port(args.port)
    if args.gemini:
        run_gemini(
            args.port,
            args.gemini_voice,
            args.open,
            to_dot=args.brain != "front",
            demo=args.demo_work,
            test_controls=args.test_controls,
            addressee_judge=True if args.addressee_judge else None,
        )
        return
    if args.cloud:
        args.front, args.tts = "livekit", "cartesia"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    tts = build_tts(args.tts, args.voice)
    clips = ClipBank()
    runtime = (
        MlxRuntime(MlxEngine(args.model or DEFAULT_REPO), voice_tr.LOCAL)
        if args.stt == "apple" and args.brain == "front" and args.front == "mlx"
        else None
    )

    judge = SmartTurn(fetch_model()) if runtime is not None else None

    def factory(ws: web.WebSocketResponse) -> Session | Conversation:
        if args.stt == "none":  # transport and interruption tests: no ears, no brain
            return Session(ws.send_bytes, ws.send_str, detector=default_detector(), synth=tts)
        from .apple import AppleSpeechToText

        stt: SpeechToText = AppleSpeechToText()
        conversation = Conversation(
            ws.send_bytes,
            ws.send_str,
            stt=stt,
            tts=SharedVoice(tts),
            brain=MlxBrain(runtime, copy=runtime.copy)
            if runtime
            else build_brain(args.brain, args.front, args.model),
            detector=default_detector(),
            clips=clips,
        )
        if judge is not None:
            conversation.use_turn_judge(judge)
        return conversation

    app = build_app(factory, test_controls=args.test_controls)
    url = f"http://127.0.0.1:{args.port}"

    async def announce(_: web.Application) -> None:
        warm = getattr(tts, "warm_up", None)
        if warm is not None:
            print("Loading the voice (the first time takes about half a minute)...", flush=True)
            await warm()
        await clips.prepare(tts, marker_phrases())
        if runtime is not None:
            await runtime.start()
        print(
            f"Dot voice is on {url} ({len(clips)} short sounds ready). Ctrl+C stops it.", flush=True
        )
        if args.open:
            webbrowser.open(url)

    async def close_voice(_: web.Application) -> None:
        if runtime is not None:
            runtime.close()
        close = getattr(tts, "aclose", None)
        if close is not None:
            await close()

    app.on_startup.append(announce)
    app.on_cleanup.append(close_voice)
    serve(app, args.port)


if __name__ == "__main__":
    main()
