"""Room cues shared by the Turkish listener and the browser.

Require an action in the room. A capitalized word or an opening comma alone
is poor evidence of a name in speech recognition. Keep the expressions in
the subset supported by both Python and JavaScript.
"""

from __future__ import annotations

# One optional vocative, with or without the comma that dictation often omits.
# Anchor the request to avoid treating reported speech as a command.
PHYSICAL_REQUEST = (
    r"^(?:\p{L}+[,.!]?\s+)?(?:lütfen\s+)?(?:"
    r"alo[,!]?\s+(?:seni duyuyorum|sesin gelmiyor|ben seni arayayım|çekmiyor)"
    r"|gel\s+(?:buraya|yanıma|bak[,!]?\s+sen\s+de)|buraya\s+gel"
    r"|(?:su['’]?yu|tuz['’]?u|ekmeği|telefon['’]?u|kumandayı|bardağı|peçeteyi)\s+"
    r"(?:bana\s+)?(?:uzat(?:ır)?|ver(?:ir)?|getir(?:ir)?)"
    r"|(?:ayakkabılarını|ayakkabını|montunu|terliklerini)\s+giy"
    r"|(?:kapıyı|pencereyi|camı|perdeyi)\s+(?:aç(?:ar)?|kapat(?:ır)?|ört(?:er)?)"
    r"|(?:yemeğini|kahvaltını|ödevini)\s+(?:bitirdin|yaptın)\s+mı"
    r"|(?:sofraya|masaya)\s+(?:gel|otur)|(?:şuraya|buraya)\s+(?:koy|bırak|otur)"
    r"|dişlerini\s+fırçala"
    r"|(?:çantanı|montunu|anahtarlarını)\s+aldın\s+mı"
    r")(?!\p{L})"
)

# These fragments are ambiguous on their own. Use only after a clear aside.
ROOM_FOLLOWUP = (
    r"(?:(?:evet|hayır|yok|tamam|hadi)[, ]+)?"
    r"(?:onu da|bunu da|şunu da|diğerini|öbürünü|bir tane daha|tamam|aferin|"
    r"(?:onu |bunu |şunu )?(?:oraya|masaya|şuraya) (?:koy|bırak)|hadi gel|teşekkürler)"
    r"[.!?…]*"
)

# Only complete, standalone requests for silence. A longer correction needs
# an answer, even when it begins with the same word.
STOP_REQUEST = (
    r"^(?:dur(?:[ ,]+dur)?|durdur|sus|sessiz ol|konuşmayı bırak"
    r"|sana (?:söylemedim|demedim|sormadım)|seninle konuşmuyorum)"
    r"(?:[ ,]+lütfen)?[.!?…]*$"
)

# Match the entire command. Reported speech or a correction must reach the brain.
PAUSE_REQUEST = (
    r"(?:lütfen[ ,]+)?(?:(?:bir|1|bi) (?:saniye|dakika)(?:[ ,]+bekle)?|"
    r"(?:biraz )?bekle(?:r misin)?|beklet|duraklat)(?:[ ,]+lütfen)?[.!?…]*"
)
RESUME_REQUEST = (
    r"(?:(?:tamam|peki|hadi|şimdi|lütfen)[ ,]+)*(?:kaldığın yerden )?"
    r"(?:devam(?: et| edebilirsin| eder misin)?|anlatmaya devam et|seni dinliyorum)"
    r"(?:[ ,]+lütfen)?[.!?…]*"
)

# A negative response can be a correction, even when it is just one word.
CONTINUERS = frozenset("evet tamam peki hı hıhı hmm hım he aynen tabii tabi anladım".split())

# A quoted request can itself be the topic of a question to the assistant.
REPORTED_SPEECH = (
    r"(?:^|\s)(?:ne demek|nasıl (?:denir|söylenir|yazılır)|diye|dedi|dedim|çevir)(?!\p{L})"
)
