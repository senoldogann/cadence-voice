"""Round-trip cost of the candidate audio transports, measured on this machine.

    uv run python local/bench_transport.py ws        # WebSocket echo, Python client (20 ms PCM frames)
    uv run python local/bench_transport.py page      # serve a page that measures the same from a browser
    uv run python local/bench_transport.py webrtc    # LiveKit server (docker, --dev) with two participants

Every mode prints median, p95 and worst in milliseconds plus the load average. They answer one
question: how much latency does the transport itself add before any speech model runs?
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import statistics
import struct
import time
from array import array

from aiohttp import WSMsgType, web

FRAME_BYTES = 640  # 20 ms of 16 kHz mono s16le
FRAMES = 400


def stats(label: str, values_ms: list[float]) -> None:
    ordered = sorted(values_ms)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    print(
        f"{label}: median {statistics.median(values_ms):.2f} ms, p95 {p95:.2f}, "
        f"worst {ordered[-1]:.2f} (n={len(values_ms)}, load {os.getloadavg()[0]:.1f})"
    )


async def echo_handler(request: web.Request) -> web.WebSocketResponse:
    socket = web.WebSocketResponse()
    await socket.prepare(request)
    async for message in socket:
        if message.type == WSMsgType.BINARY:
            await socket.send_bytes(message.data)
    return socket


async def run_ws() -> None:
    app = web.Application()
    app.router.add_get("/echo", echo_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 18765)
    await site.start()
    import aiohttp

    rtts: list[float] = []
    async with (
        aiohttp.ClientSession() as session,
        session.ws_connect("http://127.0.0.1:18765/echo") as ws,
    ):
        for index in range(FRAMES):
            sent = time.perf_counter()
            await ws.send_bytes(struct.pack("<d", sent) + bytes(FRAME_BYTES - 8))
            reply = await ws.receive()
            rtts.append((time.perf_counter() - sent) * 1000)
            await asyncio.sleep(0.02 - (time.perf_counter() - sent) % 0.02)
            del reply, index
    stats("WebSocket loopback round trip, 20 ms frames, Python client", rtts)
    await runner.cleanup()


PAGE = """<!doctype html><meta charset=utf-8><title>transport</title><pre id=out>running</pre>
<script>
const out = document.getElementById('out');
(async () => {
  const ctx = new AudioContext();
  const lines = [`AudioContext baseLatency ${(ctx.baseLatency*1000).toFixed(1)} ms, outputLatency ${(ctx.outputLatency*1000).toFixed(1)} ms, sampleRate ${ctx.sampleRate}`];
  const ws = new WebSocket(`ws://${location.host}/echo`); ws.binaryType = 'arraybuffer';
  await new Promise(r => ws.onopen = r);
  const rtts = [];
  for (let i = 0; i < %(frames)d; i++) {
    const t0 = performance.now();
    const reply = new Promise(r => ws.onmessage = r);
    ws.send(new ArrayBuffer(%(bytes)d));
    await reply;
    rtts.push(performance.now() - t0);
    await new Promise(r => setTimeout(r, 20));
  }
  rtts.sort((a, b) => a - b);
  const q = p => rtts[Math.min(rtts.length - 1, Math.ceil(p * rtts.length) - 1)];
  lines.push(`WebSocket round trip from the page: median ${q(0.5).toFixed(2)} ms, p95 ${q(0.95).toFixed(2)}, worst ${rtts[rtts.length-1].toFixed(2)} (n=${rtts.length})`);
  let worklet = 'AudioWorklet missing';
  try { await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob(['registerProcessor("p", class extends AudioWorkletProcessor { process(){ return true } })'], {type: 'text/javascript'}))); worklet = 'AudioWorklet works'; } catch (e) { worklet = 'AudioWorklet failed: ' + e; }
  lines.push(worklet);
  lines.push('DONE');
  out.textContent = lines.join('\\n');
})();
</script>"""


async def run_page() -> None:
    async def index(_: web.Request) -> web.Response:
        body = PAGE % {"frames": FRAMES, "bytes": FRAME_BYTES}
        return web.Response(text=body, content_type="text/html")

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/echo", echo_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 18766).start()
    print("open http://127.0.0.1:18766/ in the browser; serving for 120 s", flush=True)
    await asyncio.sleep(120)
    await runner.cleanup()


def burst_frames(sample_rate: int, seconds: float, loud: bool) -> list[bytes]:
    """10 ms frames of 48 kHz mono s16le: silence, or a 1 kHz tone at about -6 dBFS."""
    per_frame = sample_rate // 100
    frames: list[bytes] = []
    for index in range(int(seconds * 100)):
        samples = array("h", [0] * per_frame)
        if loud:
            for i in range(per_frame):
                samples[i] = int(
                    16000 * math.sin(2 * math.pi * 1000 * (index * per_frame + i) / sample_rate)
                )
        frames.append(samples.tobytes())
    return frames


async def run_webrtc() -> None:
    from livekit import api, rtc

    url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
    key, secret = (
        os.environ.get("LIVEKIT_API_KEY", "devkey"),
        os.environ.get("LIVEKIT_API_SECRET", "secret"),
    )
    room_name = f"bench-{int(time.time())}"

    def token(identity: str) -> str:
        return (
            api.AccessToken(key, secret)
            .with_identity(identity)
            .with_grants(api.VideoGrants(room_join=True, room=room_name))
            .to_jwt()
        )

    sender_room, listener_room = rtc.Room(), rtc.Room()
    arrivals: asyncio.Queue[float] = asyncio.Queue()

    listeners: list[asyncio.Task[None]] = []

    @listener_room.on("track_subscribed")
    def _subscribed(track: rtc.Track, *_: object) -> None:
        async def listen() -> None:
            async for event in rtc.AudioStream(track, sample_rate=48000, num_channels=1):
                data = array("h")
                data.frombytes(bytes(event.frame.data))
                if data and max(abs(x) for x in data) > 4000:
                    await arrivals.put(time.perf_counter())

        listeners.append(asyncio.create_task(listen()))

    await sender_room.connect(url, token("sender"))
    await listener_room.connect(url, token("listener"))
    source = rtc.AudioSource(48000, 1)
    await sender_room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("bench", source), rtc.TrackPublishOptions()
    )
    silence, tone = burst_frames(48000, 1.0, False), burst_frames(48000, 0.1, True)

    async def push(frames: list[bytes]) -> None:
        for data in frames:
            await source.capture_frame(rtc.AudioFrame(data, 48000, 1, len(data) // 2))

    await push(silence)  # let the subscription settle
    await source.wait_for_playout()
    delays: list[float] = []
    for _ in range(12):
        while not arrivals.empty():
            arrivals.get_nowait()
        started = time.perf_counter()  # the queue is empty: the first tone frame leaves now
        await push(tone)
        try:
            arrived = await asyncio.wait_for(arrivals.get(), 2.0)
        except TimeoutError:
            continue
        # the tone is pushed in real time: its first frame left at `started`
        delays.append((arrived - started) * 1000)
        await push(silence[:50])
        await source.wait_for_playout()
    stats("LiveKit local server, audio track, first loud frame sender->listener", delays)
    await sender_room.disconnect()
    await listener_room.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["ws", "page", "webrtc"])
    mode = parser.parse_args().mode
    asyncio.run({"ws": run_ws, "page": run_page, "webrtc": run_webrtc}[mode]())


if __name__ == "__main__":
    main()
