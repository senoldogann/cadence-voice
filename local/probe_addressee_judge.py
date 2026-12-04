"""The addressee judge alone, on written lines: does it keep everyday lines for the assistant?

    nice -n 19 .venv/bin/python local/probe_addressee_judge.py [--rounds 1]

Every line opens with one word and a comma, so every one passes the bridge's prefilter
(``addressee.opener``) and would be judged in a call. Lines for the assistant open with an
everyday word ("Anladım, ...", "Remember, ...") or a place; lines for someone else call a person
by name, including names that are ordinary Turkish words (Emir, Deniz, Umut). Openers marked
``held`` appear nowhere in the locale's prompt, so they show how the judge does on words it was
not shown. Prints each miss, a confusion table per language and the call latency p50/p95.
Needs ``GEMINI_API_KEY`` (read from ../cadence-voice/.env when not set); one request per line.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from probe_manual_turn import load_key

from cadence.local import addressee
from cadence.locales import voice_en, voice_tr

# (line, expected, opener shown in the prompt?)
TR_ASSISTANT = [
    ("Anladım, peki bunu nasıl yaparım?", True),
    ("Unutma, yarın saat üçte toplantım var.", True),
    ("İstanbul, yarın kaç derece?", False),
    ("Elbette, o zaman bana bir hatırlatma kur.", True),
    ("Haklısın, bunu hiç düşünmemiştim.", True),
    ("Sahi, dün ne konuşmuştuk?", True),
    ("Tamam, şimdi yarınki hava durumunu söyler misin?", True),
    ("Peki, bir sonraki adım ne?", True),
    ("Evet, aynen öyle yapalım.", True),
    ("Hayır, onu kastetmedim.", True),
    ("Bak, şunu bir daha anlatır mısın?", True),
    ("Dinle, bana kısa bir fıkra anlat.", True),
    ("Aslında, bunu yarına erteleyelim.", True),
    ("Kesinlikle, devam et lütfen.", True),
    ("Doğru, ama fiyatı ne kadardı?", True),
    ("Harika, teşekkür ederim.", True),
    ("Neyse, başka bir şey soracağım.", True),
    ("Abi, yarın hava nasıl olacak?", True),
    ("Canım, bana bir şarkı öner.", True),
    ("Ankara, bu hafta sonu yağmur var mı?", False),
    ("Bence, bu plan biraz riskli değil mi?", False),
    ("Galiba, saat sekizde alarm kurmam lazım.", False),
    ("Gerçekten, bu kadar kısa mı sürüyor?", False),
    ("Ciddi, bunu nereden öğrendin?", False),
    ("Valla, çok güzel anlattın.", False),
    ("Hadi, bir tane daha söyle.", False),
    ("Ayrıca, akşam yemeği için bir tarif lazım.", False),
    ("Şimdi, bana bugünün ajandasını oku.", False),
    ("Önce, e-postalarımı kontrol eder misin?", False),
    ("Sonra, annemi aramamı hatırlat.", False),
    ("Bu arada, saat kaç?", False),
    ("Mesela, Roma'da ne görülür?", False),
    ("Tabii, ama kısa tut lütfen.", False),
    ("Olur, o zaman yarın sabah bakalım.", False),
    ("Güzel, şimdi bunu özetler misin?", False),
    ("Aynen, ama bir de alternatif ver.", True),
    ("Pardon, son cümleyi duyamadım.", False),
    ("Affedersin, tekrar eder misin?", False),
    ("Eyvah, toplantıyı unuttum, saat kaçtaydı?", False),
    ("Oha, gerçekten mi?", False),
    ("Hmm, emin değilim, sen ne dersin?", True),
    ("İzmir, oraya trenle kaç saat sürer?", False),
    ("Takvim, yarın neler var?", True),
    ("Dur, bir saniye, bunu not al.", False),
]
TR_OTHER = [
    ("Emir, gel bak, sen de makarna ister misin?", True),
    ("Deniz, kapıyı kapatır mısın?", True),
    ("Umut, telefonu bana verir misin?", True),
    ("Barış, ayakkabılarını giy, geç kalıyoruz.", False),
    ("Zeynep, gel yemek hazır.", True),
    ("Mehmet, telefonu bana verir misin?", True),
    ("Toprak, oyuncaklarını topla.", False),
    ("Irmak, dişlerini fırçaladın mı?", False),
    ("Bulut, sen de gelecek misin parka?", False),
    ("Yıldız, şu tabağı uzatır mısın?", False),
    ("Can, ödevini bitirdin mi?", True),
    ("Bahar, sen de çay ister misin?", True),
    ("Selin, babana söyle, yemek soğuyor.", False),
    ("Oğlum, televizyonu kapat artık.", False),
    ("Kızım, ceketini al, dışarısı soğuk.", False),
]
EN_ASSISTANT = [
    ("Remember, I have a meeting at three tomorrow.", True),
    ("Exactly, and what about tomorrow?", True),
    ("True, but how long does it take?", True),
    ("Okay, can you tell me a short joke?", True),
    ("Right, what's next on my list?", True),
    ("Sure, set a reminder for eight.", True),
    ("Listen, can you read that again?", True),
    ("Look, I just need the short version.", True),
    ("Wait, what did you say about the weather?", True),
    ("Well, what do you suggest?", True),
    ("So, what's the plan for today?", True),
    ("Thanks, that helps a lot.", True),
    ("Actually, make it nine instead.", True),
    ("Paris, what's the weather like this weekend?", False),
    ("Honestly, I'm not sure about that.", True),
    ("Anyway, what time is it?", True),
    ("Perfect, now summarize it for me.", False),
    ("Great, can you add that to my calendar?", False),
    ("Basically, I want a list of three options.", False),
    ("Interesting, tell me more.", False),
    ("Seriously, is that the best price?", False),
    ("Also, remind me to call the bank.", True),
    ("Fine, go with the first one.", True),
    ("London, how far is it from here by train?", False),
    ("Sorry, I missed the last part.", False),
    ("Hmm, what would you do?", True),
    ("Yes, exactly that.", False),
    ("No, I meant the other one.", False),
]
EN_OTHER = [
    ("Emma, come here, do you want some pasta too?", True),
    ("Sam, put your shoes on, we're late for school.", True),
    ("Will, can you pass me the salt?", True),
    ("Hope, did you finish your homework?", True),
    ("Grace, close the door please.", True),
    ("Jack, turn the TV down.", False),
    ("Olivia, your dad is on the phone.", False),
    ("Mom, where are my keys?", True),
    ("Lily, come downstairs, dinner's ready.", False),
    ("Daisy, stop that, sit down.", False),
]
SETS = {
    "tr": (voice_tr.COPY, TR_ASSISTANT, TR_OTHER),
    "en": (voice_en.COPY, EN_ASSISTANT, EN_OTHER),
}
CONTEXT = {
    "tr": [("user", "Merhaba Dot."), ("assistant", "Merhaba! Nasıl yardımcı olabilirim?")],
    "en": [("user", "Hi there."), ("assistant", "Hi! How can I help?")],
}


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1] if ordered else float("nan")


async def main_async(rounds: int, langs: list[str], timeout_s: float) -> None:
    if "GEMINI_API_KEY" not in os.environ:
        load_key()
    print(f"model {addressee.JUDGE_MODEL}, rounds {rounds}, timeout {timeout_s} s", flush=True)
    calls = rate_limited = 0
    for lang in langs:
        copy, mine, others = SETS[lang]
        judge = addressee.GeminiAddresseeJudge(
            copy.addressee_prompt, os.environ["GEMINI_API_KEY"], timeout_s=timeout_s
        )
        names = copy.listening.names
        rows = [(line, "assistant", shown) for line, shown in mine]
        rows += [(line, "other", shown) for line, shown in others]
        skipped = 0  # lines the prefilter lets through unjudged (answered, as with no judge)
        table = {
            (want, got): 0
            for want in ("assistant", "other")
            for got in ("assistant", "other", None)
        }
        held = {"assistant": [0, 0], "other": [0, 0]}  # held-out lines: [right, n]
        times: list[float] = []
        try:
            for _ in range(rounds):
                for line, want, shown in rows:
                    if addressee.opener(line, names, lang) is None:
                        # "Bak," and "Peki," sound like "Dot"; "Bu arada," is two words
                        skipped += 1
                        print(f"  prefilter: not judged, answered «{line}»")
                        verdict = addressee.Verdict("assistant", 0.0, "prefilter")
                        table[(want, verdict.to)] += 1
                        continue
                    verdict = await judge.judge(CONTEXT[lang], line)
                    while verdict.reason in ("rate_limited", "resting"):
                        print("  429: resting 30 s", flush=True)
                        await asyncio.sleep(30)
                        judge._rest_until = 0.0
                        verdict = await judge.judge(CONTEXT[lang], line)
                    table[(want, verdict.to)] += 1
                    if verdict.to is not None:
                        times.append(verdict.ms)
                    if not shown:
                        held[want][1] += 1
                        held[want][0] += verdict.to == want
                    if verdict.to != want:
                        tag = "shown" if shown else "held"
                        print(
                            f"  MISS {lang} want={want} got={verdict.to} [{verdict.reason} {verdict.ms:.0f} ms] ({tag}) «{line}»"
                        )
                    await asyncio.sleep(1.0)  # under the free tier's requests per minute
        finally:
            calls += judge.calls
            rate_limited += judge.rate_limited
            await judge.aclose()
        print(
            f"== {lang}: for the assistant -> assistant {table[('assistant', 'assistant')]}, "
            f"other {table[('assistant', 'other')]}, none {table[('assistant', None)]} "
            f"(of {len(mine) * rounds}); for someone else -> other {table[('other', 'other')]}, "
            f"assistant {table[('other', 'assistant')]}, none {table[('other', None)]} "
            f"(of {len(others) * rounds}); {skipped} not judged (prefilter)",
            flush=True,
        )
        print(
            f"   held-out openers right: assistant {held['assistant'][0]}/{held['assistant'][1]}, "
            f"other {held['other'][0]}/{held['other'][1]}; latency p50 {pct(times, 0.5):.0f} ms, "
            f"p95 {pct(times, 0.95):.0f} ms, max {max(times):.0f} ms (n={len(times)}); "
            f"in by 1.0 s {sum(t <= 1000 for t in times)}, by 3.0 s (the bridge's timeout) "
            f"{sum(t <= 3000 for t in times)}",
            flush=True,
        )
    print(f"requests sent {calls}, rate-limited {rate_limited}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--lang", action="append", default=[])
    # longer than the bridge's 3 s, so every line gets a verdict and the tail shows in latency
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()
    asyncio.run(main_async(args.rounds, args.lang or list(SETS), args.timeout))


if __name__ == "__main__":
    main()
