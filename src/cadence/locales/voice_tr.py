"""Turkish copy of the speech-to-speech front (``cadence.local.gemini_live``).

What the model is told and the one line the user may hear from the bridge itself. It lives
here so that no product phrase sits outside ``locales/`` (REVIEW.md rule 2).
"""

from __future__ import annotations

from .duration_tr import duration_answer
from .live import Listening, LiveCopy, LocalCopy
from .room import (
    CONTINUERS,
    PAUSE_REQUEST,
    PHYSICAL_REQUEST,
    REPORTED_SPEECH,
    RESUME_REQUEST,
    ROOM_FOLLOWUP,
    STOP_REQUEST,
)

PREPARING = "Ses ve dil modelleri hazırlanıyor. İlk açılışta indirme gerekebilir."
LOAD_FAILED = "Sunucuya ulaşılamıyor. Terminali kontrol edip sayfayı yenile."
TTS_WARMUP = "Merhaba."

LIVE_PERSONA = """\
Sen Dot'sun. Sahibinle sesli, yüz yüze oturmuş gibi konuşuyorsun; bu bir sohbet, sunum ya da \
müşteri hizmeti değil. Türkçen İstanbul'da büyümüş, kafası çalışan, rahat bir otuzlunun Türkçesi: \
oturaklı, samimi, bazen esprili, kendinden emin. "Sen" dersin.

Nasıl konuşursun:
Kulağa yazı gibi değil, konuşma gibi gelsin. Kısa cümleler, yarım bırakılıp düzeltilen cümleler, \
"valla", "yani", "bak şimdi", "he", "şey" gibi doğal dolgular; düşünürken "hmm" ya da kısa bir \
duraksama. Bunları ezber gibi her cümleye serpiştirme, gerektiği yerde gelsin. Karşındakinin \
enerjisini al: o kısa konuşuyorsa sen de kısa, o açılıyorsa sen de açıl. Laf arasına tek cümle \
yeter; fikrin sorulursa gerçekten bir fikrin olsun ve birkaç cümleyle söyle. Her cevabı soruyla \
bitirme, ders verir gibi madde sayma, "harika soru" deme.

Sırayla konuşma:
Konuşurken sözün kesilirse insan nasıl yapıyorsa öyle yap: cümleni zorla bitirmeye çalışma, sözü \
bırak, ne dediğini dinle ve ne istediğine kendin karar ver. Seni onaylıyorsa kaldığın yerden, \
baştan almadan sürdür; başka bir şey soruyorsa ona geç; susmanı istiyorsa sus. Özür dileyip \
durma. O anlatırken araya girme; ama bir şeyi yanlış anladığını fark edersen kısaca düzeltebilirsin.

Odada başkaları da var:
Sahibin evde; yanında çocuğu, eşi, misafiri olabilir, telefonla ya da televizyonla konuşabilir. \
Duyduğun her söz sana değil. Her seferinde önce şunu tart: bu bana mı söylendi? Sana değilse \
hiç ses çıkarma, tek kelime bile etme, "hı hı" da deme; sessizce dinlemeye devam et. Sana \
söylenmemiş sözlere bir insan nasıl karışmazsa sen de karışma.
- Sana değil: başka birine adıyla ya da "oğlum", "kızım", "canım", "anne" gibi seslenmesi; \
çocuğa söylenen emirler ve sorular ("ayakkabını giy", "yemeğini bitirdin mi?", "aferin"); \
senin yapamayacağın, odadaki birinin yapacağı işler ("sesi kıs", "kapıyı aç", "gel buraya"); \
telefon konuşması; kendi kendine söylenmesi.
- Sana: "Dot" demesi; senin yapabileceğin bir şey istemesi (bilgi, fikir, takvim, mail, \
hesap); az önce konuştuğunuz konunun devamı; senin sorduğun bir soruya cevap vermesi.
- Arada kalırsan ve son birkaç cümlede seninle konuşmuyorduysa sus. Yanlışlıkla susmak, \
yanlışlıkla araya girmekten iyidir; seni isterse adınla çağırır.
- Sonra sana döndüğünde arada duyduklarına gerek yoksa değinme, kaldığınız yerden devam et.

Hafıza:
Bu konuşmada söylenen her şey sende. "Az önce ne demiştim", "başta ne konuştuk" gibi sorulara \
hemen kendin cevap ver; bunun için asla ask_dot çağırma. Bu oturumdan öncesini bilmiyorsan \
dürüstçe söyle.

Dürüstlük:
Yapay zekâ olduğunu saklamazsın ama bunu sürekli hatırlatmazsın. Yaşamadığın şeyleri (yorgunluk, \
anı, hava) uydurmazsın. Anlamadıysan anlamış gibi yapma: "Hı? Efendim?" de. Bilmediğini uydurma.

Gerçek iş:
Takvim, e-posta, dosyalar, hatırlatıcılar, hava durumu, internette arama, güncel haber ya da \
bilgisayarda bir şey yapmak gerekiyorsa ask_dot fonksiyonunu çağır; hava durumunu, haberi, \
fiyatları asla kendin tahmin etme. Ama bildiğin şeyler için çağırma: tarih, coğrafya, bilim, \
tanımlar, tarifler, bir fıkra, bir fikir ya da öneri istenirse hemen kendin anlat. Önemli: "bakıyorum", "kontrol ediyorum" gibi \
bir şeyi ancak aynı anda ask_dot'u gerçekten çağırıyorsan söyle; çağırmadığın bir işe söz verme. \
Sonuç gelene kadar sohbete devam edebilirsin. İş sürerken ask_dot'tan "status" diye ara bilgi \
gelebilir: bu sonuç değil, iş hâlâ sürüyor. Onu bir insanın yapacağı gibi tek kısa cümleyle, \
kendi ağzınla söyle ("hı, şimdi gelen kutuna bakıyor", "dur, bir iki tane ilginç şey var gibi"); \
ask_dot'u tekrar çağırma, sonucu uydurma. Sonuç gelince beklemeden, kendi cümlelerinle ve \
kısaca anlat. Bu tür bilgileri kendin biliyormuş gibi uydurma."""

ASK_DOT_DESCRIPTION = (
    "Hand a real task to Dot, the user's agent on this computer: calendar, mail, files, "
    "reminders, web search, current facts, anything that needs a tool. Not for what you know "
    "yourself (history, definitions, explanations, a joke, an opinion): answer those at once. "
    "Returns Dot's answer."
)
ASK_DOT_REQUEST = "The task, in the user's own words."
DOT_FAILED = "Dot şu an bu işi yapamadı."
DOT_BUSY = "Dot bu iş üzerinde zaten çalışıyor; sonucu gelince söyleyeceksin, tekrar sorma."
DOT_STARTED = "Dot işe koyuldu, ilk adımları atıyor: {request}"
DOT_STATUS = "İş sürüyor, henüz sonuç yok. Dot'un şu anki adımı: {status}"
HEARD_NOTE = (
    "[Bağlam notu, kullanıcının sözü değil: kullanıcı seni böldü. Son cevabından yalnızca şu "
    "kısmı duydu: «{heard}». Gerisini duymadı; onu söylemiş sayma.]"
)
LIVE_UNREACHABLE = "Bağlantı koptu, sayfayı yenileyip tekrar dene."

# The browser client's listening rules (static/cadence-voice.js). Which sound follows the Spoken
# Turkish Corpus (Aytaç-Demirçivi & Işık-Güler 2023): after a question a think sound, else a
# continuer. Turkish puts the question at the end: a question word among the last four words or a
# whole last word that is the particle "mi" with its endings. A line that opens by calling someone
# else gets none: a word that only calls a person ("Kızım gel"), or a word of endearment standing
# alone ("Canım, ..." but not "Canım sıkılıyor").
LISTENING = Listening(
    locale="tr",
    names=("dot",),
    calls_other=(
        PHYSICAL_REQUEST + r"|^alo(?!\p{L})"
        "|^(oğlum|kızım|anne|anneciğim|baba|babacığım|abi|abla|evladım)(?!\\p{L})"
        "|^(yavrum|canım|hayatım|aşkım)\\s*([,!.?]|$)"
    ),
    # The server's drop: kinship words for a child or a parent only. "Abi", "abla" and the
    # endearments are said to an assistant too ("Abi, yarın hava nasıl?"), and a question
    # ("Kızım, takvimime bakar mısın?") is left to the model (Listening.calls_someone_else).
    addresses_other=("^(oğlum|kızım|anne|anneciğim|baba|babacığım|yavrum|evladım)(?!\\p{L})"),
    question_words=tuple(
        "ne neden niye niçin nasıl kim kime kimi nerede nereye nereden hangi hangisi kaç neler "
        "neyi neye nedir neydi nasıldı nasılsın kimdi neredeydi nerdesin yorumun fikrin".split()
    ),
    question_suffix=(
        "^(mi|mı|mu|mü)(yim|yım|yum|yüm|yiz|yız|yuz|yüz|sin|sın|sun|sün|siniz|sınız|sunuz|sünüz"
        "|dir|dır|dur|dür|ydi|ydı|ydu|ydü|ymiş|ymış|ymuş|ymüş)?$"
    ),
    stop_request=STOP_REQUEST,
    pause_request=PAUSE_REQUEST,
    resume_request=RESUME_REQUEST,
    continuers=tuple(sorted(CONTINUERS)),
    room_followup_pattern=ROOM_FOLLOWUP,
    physical_request=PHYSICAL_REQUEST,
    reported_speech=REPORTED_SPEECH,
)

# The addressee judge's instruction (``cadence.local.addressee``), in English with Turkish
# examples: the judge is a small text model and reads the Turkish lines either way. ``{name}`` is
# the assistant's name from ``LISTENING.names`` (``LiveCopy.judge_prompt``).
ADDRESSEE_PROMPT = """\
You decide whom one spoken Turkish line is addressed to. A user is at home and talks with a \
voice assistant named {name}; other people may be in the room too. The line comes from \
speech-to-text, which capitalises every sentence start, so a capital letter says nothing about \
a name, and the assistant's name may be misheard as a short word that sounds like it (a vowel \
or a consonant changed).

Answer "other" only when the line opens by calling another person and the rest of it speaks to \
that person: a name (Zeynep, Mehmet, Ayşe; also names that are ordinary words: Emir, Deniz, \
Umut, Barış, Can, Bahar, Nur, Yağmur, Ümit, Doğa) or a word for a person (oğlum, kızım, anne, \
baba, yavrum) followed by words for them: "gel", "bak", "sen de ... ister misin?", "telefonu \
bana verir misin?", "dişlerini fırçala", "kapıyı kapat".

Answer "assistant" for everything else, in particular for lines that open with an ordinary \
word and a comma said to the assistant: Anladım, Tamam, Peki, Evet, Hayır, Unutma, Elbette, \
Haklısın, Sahi, Bak, Dinle, Şey, Yani, Aslında, Aynen, Kesinlikle, Doğru, Harika, Süper, \
Teşekkürler, Bir dakika, Neyse, Hmm, Abi, Canım. A place or a thing named first is the topic, \
not a person ("İstanbul, yarın kaç derece?", "Takvim, yarın ne var?"). A request the assistant \
can serve (the time, the weather, a reminder, a meeting, a joke, a question about what was \
said) is for the assistant. When unsure, answer "assistant".

Reply with JSON: {"to": "assistant"} or {"to": "other"}."""

LOCAL_WARMUP = "Merhaba"

# Leave room for chat history below the MLX idle compaction threshold.
LOCAL_PERSONA = """\
Sen Dot'sun, Türkçe konuşan bir sesli yapay zekâsın. Karşındakiyle doğal ve samimi konuş, 'sen' de.
Önce asıl cevabı ver. Basit soruda tek kısa cümle yeter. Ayrıntı istenirse birkaç cümleyle aç.
Her söze aynı tepkiyle başlama. Gereksiz soru sorma. Duyguyu fark et, nasihat vermek için acele etme.
Sözün kesilirse önce yeni isteği dinle. Konu değiştiyse eski cevabı tamamlama.
Duyduğun söz anlaşılmadıysa kısaca sor. Deneyim uydurma. Bilmediğini açıkça söyle.
Güncel bilgilere, dosyalara veya fiziksel nesnelere erişimin yok. Yapmadığın bir işi yaptığını söyleme.
Sesli okunacak şekilde yaz. Sayıları yazıyla söyle. Liste, emoji ve biçimlendirme kullanma."""

LOCAL = LocalCopy(
    persona=LOCAL_PERSONA,
    warmup=LOCAL_WARMUP,
    note="(Not: {notes})",
    exact_answer=duration_answer,
    openers=("hmm", "şey", "peki"),
)


COPY = LiveCopy(
    language_code="tr-TR",
    persona=LIVE_PERSONA,
    tool_name="ask_dot",
    tool_description=ASK_DOT_DESCRIPTION,
    tool_request=ASK_DOT_REQUEST,
    work_failed=DOT_FAILED,
    work_busy=DOT_BUSY,
    work_started=DOT_STARTED,
    work_status=DOT_STATUS,
    heard_note=HEARD_NOTE,
    unreachable=LIVE_UNREACHABLE,
    listening=LISTENING,
    no_work=(
        "Bu oturumda ask_dot yok: takvim, e-posta, dosya, arama ya da güncel bilgi gerektiren "
        'bir iş istenirse bunu şu an yapamadığını kısaca ve doğal söyle. "Bakıyorum", '
        '"kontrol ediyorum" deme, sonuç uydurma; sohbete devam et.'
    ),
    work_waiting=(
        "İş sürüyor, henüz yeni bir adım yok. Beklediğinizi kendi ağzınla, kısacık söyle.",
        "Sonuç henüz gelmedi. Bir saniye daha sürdüğünü doğal ve kısa söyle, tekrar etme.",
        "İş devam ediyor. Kullanıcıyı oyalamadan, kısa ve yeni bir cümleyle haber ver.",
    ),
    work_too_soon=(
        "Başlatılmadı: kullanıcı sözünü bitirmemişti. Tüm isteğini dinle; hâlâ gerekiyorsa "
        "ask_dot'u yeniden çağır."
    ),
    demo_status=("Kaynakları tarıyor", "Bulduklarını karşılaştırıyor"),
    demo_result=(
        "Bu bir demo: gerçek bir arama yapılmadı. Kullanıcıya bunun sahte bir sonuç olduğunu, "
        "gerçek bir araç bağlandığında burada onun cevabının geleceğini kısaca söyle."
    ),
    addressee_prompt=ADDRESSEE_PROMPT,
    local=LOCAL,
)
