"""How long does MLX take to read N new tokens after a cached conversation, and where is it slow?

The cache holds the persona and one user turn. N more tokens are fed and one token is generated,
the way a reply or an early read of a prefix does; the cache is cut back before the next size.
The first round also compiles whatever each size needs, so two rounds are printed.

nice -n 19 .venv/bin/python local/bench_feed_batch.py [repo]
"""

import statistics
import sys
import time

from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

from cadence.local.mlx_brain import DEFAULT_REPO
from cadence.locales.voice_tr import LOCAL_PERSONA

TEXT = (
    "Bugün işten çıkınca markete uğradım, sonra eve gelip biraz dinlendim ve akşam yemeği için "
    "ne pişirsem diye düşündüm ama bir türlü karar veremedim, sence ne yapsam daha iyi olur?"
)
SIZES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 32]
REPEATS = 3

repo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPO
model, tokenizer = load(repo)[:2]
sampler = make_sampler(temp=0.5)
opening = tokenizer.apply_chat_template(
    [{"role": "system", "content": LOCAL_PERSONA}, {"role": "user", "content": "Merhaba"}],
    add_generation_prompt=True,
)
more = tokenizer.encode(TEXT, add_special_tokens=False)
cache = make_prompt_cache(model)
for _ in stream_generate(
    model, tokenizer, opening, max_tokens=1, sampler=sampler, prompt_cache=cache
):
    pass
held = cache[0].offset
print(f"{repo}: {held} tokens cached; tokens fed -> ms to the first token")
for _ in range(2):
    row = []
    for size in SIZES:
        took = []
        for _ in range(REPEATS):
            trim_prompt_cache(cache, cache[0].offset - held)
            start = time.perf_counter()
            for _ in stream_generate(
                model, tokenizer, more[:size], max_tokens=1, sampler=sampler, prompt_cache=cache
            ):
                took.append(time.perf_counter() - start)
                break
        row.append(f"{size}:{1000 * statistics.median(took):.0f}")
    print("  ".join(row))
