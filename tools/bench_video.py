"""The 60-second Cadence off / on comparison video, cut from cadence-bench's own recordings.

    python3 tools/bench_video.py bench/recordings/2026-12-04-gemini-4-live-quick [-o out.mp4]

Four moments, each shown with Cadence off and then on, 7.5 s apiece (8 x 7.5 s = 60 s): a cough
under the voice, a short "evet" under it, an interruption, and a line for someone else in the
room. The pictures and the sound are the bench's recordings (left channel: the virtual microphone,
right: what the page played), so the video shows the same events the scorecard counts. Each
moment is centred on the recording's ``event`` mark (``<scene>-r<rep>.json``); a recording without
one is centred on the start of its Nth spoken line, found from the microphone channel.

Needs ffmpeg (with libx264). Labels are drawn with ffmpeg's drawtext when it has it, else with
Pillow when it is installed, else the band is only coloured (red: off, green: on). Standard
library only otherwise; nothing is installed.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

WIDTH, HEIGHT, BAND = 1280, 720, 120
PRE_S, POST_S = 4.0, 3.5  # a scene's recording ends ~4 s after its event
# (scene id suffix, what happens, which spoken line to centre on when there is no mark)
MOMENTS = (
    ("-noise-cough", "a cough under the voice", 2),
    ("-yield-evet", 'a short "evet" under the voice', 2),
    ("-barge-in", "the user cuts in", 2),
    ("-side-talk", "a line for someone else in the room", 2),
)
ARMS = (("off", "Cadence OFF", "0xb3261e"), ("on", "Cadence ON", "0x1e7b46"))
FONTS = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def find_recording(folder: Path, arm: str, suffix: str) -> Path | None:
    matches = sorted((folder / arm).glob(f"*{suffix}*-r*.wav"))
    return matches[0] if matches else None


def utterance_starts(path: Path, threshold: float = 0.02, gap_s: float = 0.8) -> list[float]:
    """Seconds at which a stretch of speech starts on the left (microphone) channel."""
    with wave.open(str(path)) as handle:
        rate, channels = handle.getframerate(), handle.getnchannels()
        samples = array.array("h", handle.readframes(handle.getnframes()))
    frame = rate // 50
    starts: list[float] = []
    last_loud = -1e9
    for index in range(0, len(samples) // channels - frame, frame):
        chunk = samples[index * channels : (index + frame) * channels : channels]
        rms = math.sqrt(sum(v * v for v in chunk) / len(chunk)) / 32768
        t = index / rate
        if rms >= threshold:
            if t - last_loud > gap_s:
                starts.append(t)
            last_loud = t
    return starts


def event_time(path: Path, nth_line: int) -> float:
    marks_file = path.with_suffix(".json")
    if marks_file.is_file():
        marks = json.loads(marks_file.read_text()).get("marks_s", {})
        if "event" in marks:
            return float(marks["event"])
    starts = utterance_starts(path)
    return starts[min(nth_line, len(starts)) - 1] if starts else PRE_S


def has_drawtext() -> bool:
    filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return " drawtext " in filters.stdout


def label_png(path: Path, title: str, subtitle: str, color: str) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False
    image = Image.new("RGB", (WIDTH, BAND), "#" + color[2:])
    draw = ImageDraw.Draw(image)
    font_path = next((f for f in FONTS if Path(f).is_file()), None)
    big = ImageFont.truetype(font_path, 46) if font_path else ImageFont.load_default()
    small = ImageFont.truetype(font_path, 24) if font_path else ImageFont.load_default()
    draw.text((32, 14), title, fill="white", font=big)
    draw.text((32, 76), subtitle, fill="#e8e8e8", font=small)
    image.save(path)
    return True


def render_segment(
    recording: Path, start: float, out: Path, title: str, subtitle: str, color: str, work: Path
) -> None:
    duration = PRE_S + POST_S
    waves = (
        f"[0:a]asplit=2[a1][a2];[a1]showwaves=s={WIDTH}x{HEIGHT - BAND}:mode=cline:"
        f"split_channels=1:colors=0x9aa5b1|0x4fd1c5:rate=30[w];"
        f"color=c={color}:s={WIDTH}x{HEIGHT}:r=30:d={duration}[bg];"
        f"[bg][w]overlay=0:{BAND}[v0];[a2]pan=stereo|c0<c0+c1|c1<c0+c1[a]"
    )
    inputs = ["-ss", f"{max(0.0, start):.2f}", "-t", f"{duration}", "-i", str(recording)]
    png = work / (out.stem + ".png")
    if has_drawtext():
        font = next((f for f in FONTS if Path(f).is_file()), "")
        text = title.replace(":", r"\:").replace("'", "")
        sub = subtitle.replace(":", r"\:").replace("'", "")
        graph = (
            f"{waves};[v0]drawtext=fontfile='{font}':text='{text}':x=32:y=14:fontsize=46:"
            f"fontcolor=white,drawtext=fontfile='{font}':text='{sub}':x=32:y=76:fontsize=24:"
            "fontcolor=white[v]"
        )
    elif label_png(png, title, subtitle, color):
        inputs += ["-loop", "1", "-i", str(png)]
        graph = f"{waves};[v0][1:v]overlay=0:0:shortest=1[v]"
    else:
        graph = f"{waves};[v0]null[v]"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
        "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-ar", "48000", "-t", f"{duration}", str(out),
    ]  # fmt: skip
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recordings", type=Path, help="bench/recordings/<date>-<model>[-quick]")
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not installed (brew install ffmpeg); nothing was made.", file=sys.stderr)
        return 1
    output = args.output or args.recordings / "cadence-off-on.mp4"
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        segments: list[Path] = []
        for suffix, what, nth in MOMENTS:
            for arm, title, color in ARMS:
                recording = find_recording(args.recordings, arm, suffix)
                if recording is None:
                    print(f"skipped: no {arm} recording of *{suffix}", file=sys.stderr)
                    continue
                start = event_time(recording, nth) - PRE_S
                segment = work / f"{len(segments):02d}-{arm}.mp4"
                subtitle = f"{recording.stem}: {what}  |  top: user (virtual mic), bottom: agent"
                render_segment(recording, start, segment, f"{title}: {what}", subtitle, color, work)
                segments.append(segment)
        if not segments:
            print("no recordings found", file=sys.stderr)
            return 1
        listing = work / "list.txt"
        listing.write_text("".join(f"file '{s}'\n" for s in segments))
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", str(output)],
            check=True,
        )  # fmt: skip
    print(f"wrote {output} ({len(segments)} segments of {PRE_S + POST_S:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
