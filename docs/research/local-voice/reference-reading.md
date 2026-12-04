# Reference recording: text to read (about 30 seconds)

Why: the voice-cloning models (Chatterbox, VoxCPM2, F5-style) copy the reference voice, so a clean, calm, natural recording of a real person is the best input. The FLEURS clips used so far are read-aloud sentences from a dataset (CC-BY-4.0, 19 s), so they sound like reading, not talking.

One command (quiet room, microphone about 20 cm away, no music, no fan):

```sh
sh local/tts/record_reference.sh            # saves ~/Dot-voice/owner_reference.wav, 30 s
```

Read this at your normal speaking speed, as if you were telling it to a friend. Do not read like a news anchor. Pauses and a small laugh are fine.

> Merhaba, ben Dot. Bugün hava nasıl, uykunu aldın mı? Sana şöyle bir şey anlatayım: dün akşam takvime baktım ve yarın sabah dokuzda bir toplantın olduğunu gördüm. Hmm, biraz erken ama halledebiliriz. Önce raporu bitirelim, sonra kahve molası verelim, olur mu? Eğer bir şey takılırsa hemen söyle, birlikte bakarız. Aslında bence en zor kısmı geride bıraktık. Haydi, başlayalım!

Then, optional, 10 more seconds for the short sounds Cadence plays while the model is still thinking (each one alone, with about a second of silence between them):

> Hı hı. ... Hmm. ... Evet. ... Tamam. ... Bir saniye. ... Şöyle bakalım.

Those short clips can be played back at once (about 0 ms) while the real answer is still being made, so the models that cannot say "hmm" as a hum (none of Canora and Pocket do, see `tts-natural-A.md`) are not needed for it.

Check: `ffprobe -hide_banner ~/Dot-voice/owner_reference.wav` should say mono, 24000 Hz, about 30 s. The script prints mean and max volume: mean around -25 to -18 dB and max below -1 dB is good (not clipped, not too quiet).
