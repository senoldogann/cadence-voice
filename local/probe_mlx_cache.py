"""Can the conversation's KV cache be kept between turns on MLX? Prefill per turn and first token.

nice -n 19 .venv/bin/python local/probe_mlx_cache.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import SENTENCES
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

from cadence.local.brains import FRONT_PERSONA

model, tok = load("mlx-community/gemma-3-4b-it-4bit")
sampler = make_sampler(temp=0.6)
cache = make_prompt_cache(model)
cached: list[int] = []
history: list[dict[str, str]] = []
print("trimmable:", can_trim_prompt_cache(cache))


def prompt_ids(user: str) -> list[int]:
    messages = [{"role": "system", "content": FRONT_PERSONA}]
    messages += [*history, {"role": "user", "content": user}]
    return tok.encode(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))


for text in ["ısınma", *SENTENCES, *SENTENCES[:3]]:
    ids = prompt_ids(text)
    common = 0
    while common < min(len(ids), len(cached)) and ids[common] == cached[common]:
        common += 1
    common = min(common, len(ids) - 1)
    drop = len(cached) - common
    if drop:
        trim_prompt_cache(cache, drop)
    start = time.perf_counter()
    first = None
    out, generated = "", []
    for r in stream_generate(
        model, tok, ids[common:], max_tokens=40, sampler=sampler, prompt_cache=cache
    ):
        if first is None:
            first = (time.perf_counter() - start) * 1000
        out += r.text
        generated.append(r.token)
    offset = cache[0].offset if hasattr(cache[0], "offset") else -1
    cached = (ids + generated)[: len(ids) + len(generated)]
    cached = cached[:offset] if offset >= 0 else cached
    history += [{"role": "user", "content": text}, {"role": "assistant", "content": out.strip()}]
    print(
        f"prefill {len(ids) - common:3d} of {len(ids):3d} tokens, first token {first:4.0f} ms, offset {offset}  {out.strip()[:60]!r}"
    )
