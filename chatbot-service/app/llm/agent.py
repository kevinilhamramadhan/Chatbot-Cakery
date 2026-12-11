"""LLM agent: RAG retrieval + scope guard + tool calling.

Design note: tool outputs are returned to the user verbatim instead of being fed
back to the LLM for a second pass. With a small model (qwen3:1.7b) this keeps
real data (prices, order summaries) accurate and avoids hallucinated rephrasing.
"""

import asyncio
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.conversation import bahasa
from app.conversation.context import get_turn_context_or_none
from app.conversation.states import text_is_negative
from app.core.config import settings
from app.llm.client import get_llm
from app.llm.prompt import SYSTEM_PROMPT, TOOL_REMINDER
from app.rag.store import retrieve
from app.tools.registry import NAMA_TOOL_OWNER, TOOLS_BY_NAME, tools_untuk

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# "Rp50.000", "Rp 50000", "50.000 rupiah" — any money the model typed itself.
_PRICE_RE = re.compile(r"(rp\s?\d|\d[\d.,]*\s*(rupiah|ribu\b))", re.IGNORECASE)
# A report the model typed itself is as invented as a price it typed itself.
# Observed live: an Owner asking "produk apa yang paling laku bulan ini?" got a
# whole "📈 *Analitik Bisnis*" block with no tool call behind it.
_REPORT_RE = re.compile(r"(📊|📈|laporan keuangan|analitik bisnis)", re.IGNORECASE)
_TOOLNAME_RE = re.compile(
    r"\b(get_menu|get_product_detail|add_to_cart|compare_products|get_order_status|"
    r"check_payment_status|cancel_order|escalate_to_admin|financial_report|"
    r"business_analytics|check_cart|resend_payment_method|send_apology|update_cart|"
    r"pay_remaining|set_language)\b",
    re.IGNORECASE,
)
# Templat N18 ("data pesanan tidak bisa diubah setelah tagihannya terbit").
_DIUBAH_RE = re.compile(r"(bisa diubah|be changed)", re.IGNORECASE)
_TAGIHAN_RE = re.compile(r"(tagihan|invoice)", re.IGNORECASE)
_MINTA_CARA_BAYAR_RE = re.compile(
    r"\b(qr|qris|qrnya|va|vanya|virtual account|kode bayar|nomor rekening|rekening|"
    r"link bayar|link pembayaran|cara bayar|payment link)\b", re.IGNORECASE)
_UBAH_RE = re.compile(r"\b(ganti|ubah|diubah|tukar|pindah|pakai|pake|change|switch|use)\b",
                      re.IGNORECASE)

# Konstanta versi Indonesianya dipertahankan untuk uji; jalur sungguhan memakai
# _di_luar_cakupan() supaya ikut bahasa pelanggan.
OUT_OF_SCOPE_REPLY = bahasa.teks("di_luar_cakupan", bahasa.ID, toko=settings.store_name)


def _di_luar_cakupan(lang: str) -> str:
    return bahasa.teks("di_luar_cakupan", lang, toko=settings.store_name)


def _clean(text: str | None) -> str:
    if not text:
        return ""
    return _THINK_RE.sub("", text).strip()


# Awalan penanda keluaran tool, dihitung sekali dari templat supaya tidak
# pernah menyimpang dari teks yang benar-benar dikirim.
_AWALAN_MENU = tuple(
    bahasa.teks("menu_judul", l, toko=settings.store_name).split("{")[0][:12]
    for l in (bahasa.ID, bahasa.EN)
)
_AWALAN_TAKEOVER = tuple(
    bahasa.teks("diteruskan_ke_admin", l)[:24] for l in (bahasa.ID, bahasa.EN)
)


# Balasan "belum tahu" milik model sendiri. Di riwayat ia jadi contoh terkuat
# untuk giliran berikutnya: terukur di gladi demo, sesudah "toko dimana?"
# (memang tak ada FAQ-nya), "jam buka" dan "kirim luar kota" ikut dijawab
# "belum punya infonya" padahal FAQ yang tepat terambil — di sesi baru keduanya
# dijawab benar. Giliran seperti ini tidak membawa informasi apa pun untuk
# percakapan, jadi pasangan tanya-jawabnya dibuang dari riwayat.
_TIDAK_TAHU_RE = re.compile(
    r"(belum punya info|belum ada di catatanku|belum punya informasi|"
    r"don't have that information|do not have that information)",
    re.IGNORECASE,
)
# Balasan ceria untuk pujian. Terukur: "saya agak kecewa sih" sesudah permintaan
# maaf dijawab "Hehe, makasih banyak kak! Senang banget kalau suka".
_CERIA_RE = re.compile(
    r"(senang banget kalau suka|senang kalau suka|makasih banyak kak|glad you (liked|enjoyed))",
    re.IGNORECASE,
)
_AWALAN_MAAF = tuple(bahasa.teks("maaf_keluhan", l)[:30] for l in (bahasa.ID, bahasa.EN))
# Jawaban FAQ yang menyebut admin adalah janji: "pesanan custom ditangani admin
# kami" tanpa ada yang dikabari membuat pelanggan menunggu orang yang tidak
# pernah datang (terukur 8 Okt 2026). Jadi tawaran sambungnya ikut dikirim.
# Penandanya isi jawaban itu sendiri, bukan kata kunci di pesan pelanggan: topik
# mana yang butuh admin diatur dari Admin Site, tanpa deploy dan tanpa melatih
# ulang model.
_JANJI_ADMIN_RE = re.compile(r"\badmin\b", re.IGNORECASE)


def riwayat_bersih(history: list[dict]) -> list[dict]:
    """Riwayat tanpa pasangan tanya-jawab yang jawabannya "belum tahu"."""
    bersih: list[dict] = []
    for h in history:
        if h["role"] != "user" and _TIDAK_TAHU_RE.search(h["content"] or ""):
            if bersih and bersih[-1]["role"] == "user":
                bersih.pop()
            continue
        bersih.append(h)
    return bersih


def pesan_pembuka(lang: str) -> tuple[SystemMessage, SystemMessage]:
    """Dua blok system yang mengapit riwayat — satu-satunya tempat bentuknya
    ditulis, supaya pemanasan (main._warmup_models) mengirim prefix yang persis
    sama dengan giliran sungguhan. Ollama menggabungkan kedua blok ini ke atas,
    jadi arahan bahasa ikut menjadi bagian prefix KV-cache; pemanasan yang lupa
    menyertakannya (seperti dulu) menghangatkan bentuk yang tak pernah dipakai,
    dan pelanggan pertama tiap bahasa menunggu prefill ±55 detik."""
    return (SystemMessage(content=SYSTEM_PROMPT),
            SystemMessage(content=TOOL_REMINDER + bahasa.arahan(lang)))


def pertanyaan_dengan_konteks(user_text: str, rag_context: str | None) -> str:
    """Pesan pelanggan seperti yang diterima model: FAQ hasil RAG menumpang di depannya.

    Satu-satunya tempat bentuk ini ditulis — dataset fine-tuning
    (finetune/generate_dataset.py) memanggil fungsi yang sama, jadi yang dilatih
    dan yang dilayani tidak bisa bergeser diam-diam.
    """
    if not rag_context:
        return user_text
    return ("KONTEKS FAQ (jawab pertanyaan umum berdasarkan ini):\n"
            + rag_context + "\n\nPertanyaan pelanggan: " + user_text)


def _history_view(content: str) -> str:
    """Compact view of a past bot reply for the LLM's context window.

    Raw tool outputs (menu list, product detail) must NOT re-enter the context:
    the small model copies them verbatim as its next answer instead of calling
    the tool — no photo gets queued and prices go stale. A short marker keeps
    the conversational thread while forcing a fresh tool call to show data again.
    """
    # Kedua bahasa dicocokkan: kalau hanya awalan Indonesia yang dicari, menu
    # berbahasa Inggris tidak pernah terkompres dan masuk utuh ke konteks —
    # persis keadaan yang fungsi ini dibuat untuk mencegah.
    if content.startswith(_AWALAN_MENU):
        return "[Aku sudah menampilkan daftar menu via tool get_menu]"
    if content.startswith(_AWALAN_TAKEOVER):
        # Left verbatim, this reply is the single strongest example in the
        # window and the model copies it: measured, an ordinary "aku mau bento
        # cookies 2" flipped from add_to_cart 3/3 to escalate_to_admin 3/3 once
        # this sentence was in the history.
        return "[Aku sudah meneruskan permintaan itu ke admin via tool escalate_to_admin]"
    if content.startswith(_AWALAN_MAAF):
        return ("[Aku sudah minta maaf atas keluhan itu via tool send_apology "
                "dan menawarkan sambung ke admin]")
    if content.startswith("*") and ("Harga:" in content or "Price:" in content):
        produk = content.split("*")[1] if content.count("*") >= 2 else "produk"
        return (
            f"[Aku sudah menampilkan detail {produk} + fotonya via tool "
            f"get_product_detail, dan menanyakan mau pesan berapa banyak]"
        )
    if len(content) > 200:
        return content[:200] + " …(dipotong)"
    return content


async def run_agent(wa_number: str, user_text: str, history: list[dict]) -> str:
    # 1) Retrieval + scope guard (PROMPT §7). retrieve() does blocking I/O
    # (Ollama embed + Chroma query) — keep it off the event loop.
    retrieval = await asyncio.to_thread(retrieve, user_text)
    # Satu kata tanpa tanda tanya ("ok", "yes", "batal") bukan pertanyaan FAQ.
    # Sejak pertanyaan FAQ diindeks tersendiri, pesan sependek itu ikut lolos
    # ambang kemiripan: terukur 8 Okt 2026, "yes" dijawab dengan isi FAQ kue
    # custom. Dataset latih pun tidak pernah memberi konteks pada pesan pengisi.
    pendek = len(user_text.split()) < 2 and "?" not in user_text
    rag_context = retrieval.context_text() if retrieval.in_scope and not pendek else None
    logger.info(
        "RAG best_sim=%.3f in_scope=%s", retrieval.best_similarity, retrieval.in_scope
    )
    _ctx = get_turn_context_or_none()
    if _ctx is not None:
        _ctx.rag_similarity = retrieval.best_similarity
        _ctx.rag_in_scope = retrieval.in_scope

    # LATENCY, not cosmetics: Ollama reuses its KV cache only for the longest
    # COMMON PREFIX of the prompt, and the system block (with the 9 tool
    # definitions right behind it) is that prefix. The FAQ context used to be
    # concatenated into this block, so it changed on every turn and invalidated
    # the whole prefix — each turn re-prefilled ~2.5k tokens on CPU. Measured on
    # this host: variable system block = 39-46s/turn, constant = 3-6s/turn.
    # So the system block stays byte-identical and the retrieved context rides
    # along with the question instead.
    from app.conversation import store

    lang = await store.get_lang(wa_number)

    pembuka, pengingat = pesan_pembuka(lang)
    messages: list = [pembuka]
    for h in riwayat_bersih(history):
        messages.append(
            HumanMessage(content=h["content"])
            if h["role"] == "user"
            else AIMessage(content=_history_view(h["content"]))
        )
    # Routing reminder (see TOOL_REMINDER note in prompt.py: Ollama collates it
    # into the top system block — the dataset/eval reproduce that placement).
    #
    # Bahasa balasan bebas ditempel di sini, BUKAN diserahkan ke model seperti
    # dulu: sesi sudah memutuskannya (orchestrator memanggil bahasa.deteksi lalu
    # menyimpannya), dan model yang menebak sendiri tiap giliran salah pada
    # pesan pendek — "ok" dijawab bahasa Inggris. Prefix KV-cache tetap aman:
    # kalimatnya konstan per bahasa, jadi bentuk prompt bertambah dari dua
    # (peran) jadi empat, bukan berubah tiap giliran.
    messages.append(pengingat)
    messages.append(HumanMessage(content=pertanyaan_dengan_konteks(user_text, rag_context)))

    # Daftar tool bergantung peran (lihat registry.tools_untuk): pelanggan,
    # Owner, atau tanpa tool sama sekali untuk Admin/Staff. Prefix KV-cache tetap
    # aman: daftarnya konstan per peran, bukan berubah tiap giliran. Daftar
    # kosong tidak di-bind, supaya permintaan ke Ollama tidak membawa "tools": [].
    tools = await tools_untuk(wa_number)
    diizinkan = {t.name for t in tools}
    llm = get_llm().bind_tools(tools) if tools else get_llm()

    try:
        ai: AIMessage = await llm.ainvoke(messages)
    except Exception as exc:  # noqa: BLE001
        logger.exception("LLM invocation failed: %s", exc)
        return bahasa.teks("gangguan_llm", lang)

    # 2) No tool call -> direct answer (FAQ / greeting / refusal).
    if not getattr(ai, "tool_calls", None):
        answer = _clean(ai.content)
        # FAQ yang jelas dimaksud dijawab dengan teks FAQ-nya sendiri, bukan
        # tulisan ulang model (lihat app/rag/faq_baku.py).
        if rag_context:
            from app.rag import faq_baku

            try:
                baku = await asyncio.to_thread(
                    faq_baku.pilih, getattr(retrieval, "kandidat", []), answer, lang,
                    bahasa.deteksi(user_text) == bahasa.EN)
            except Exception as exc:  # noqa: BLE001 - jangan menjatuhkan giliran
                logger.warning("pemilihan jawaban FAQ baku gagal: %s", exc)
                baku = None
            if baku:
                logger.info("FAQ dijawab dengan teks baku (%s)", baku[1])
                if _JANJI_ADMIN_RE.search(baku[0]):
                    from app.conversation import escalation

                    await store.set_pending_escalation(wa_number, user_text)
                    return baku[0] + "\n\n" + escalation.teks_tawaran(lang)
                return baku[0]
        # A price the model typed itself is a made-up price. Observed live, even
        # on v4: "menu apa aja yang ada?" sometimes skips get_menu and answers
        # "• Cupcakes isi 9 Vanilla — Rp120.000" — products and prices that do
        # not exist. Spec rule: never invent harga/stok. So if a reply quotes
        # money without a tool having produced it, throw it away and serve the
        # real catalogue instead.
        if answer and _PRICE_RE.search(answer):
            # A price the model typed itself is invented, and the spec forbids
            # inventing harga/stok — so the sentence is dropped. What replaces it
            # is deliberately NOT chosen by classifying the question: guessing
            # "this looks like a menu question" answered "udah aku bayar kok"
            # with the entire price list. Say nothing we cannot ground, and let
            # the customer's next message route normally through the model.
            logger.warning("Ungrounded price in a tool-less reply — dropping it")
            return bahasa.teks("harga_dari_sistem", lang)
        # Same rule, other shapes: a report with no tool behind it is invented,
        # and the internal tool names are not something a customer should read.
        if answer and _REPORT_RE.search(answer):
            logger.warning("Ungrounded report in a tool-less reply — dropping it")
            # "Coba minta lagi ya" hanya benar untuk Owner; pelanggan biasa
            # tidak punya tool laporan, jadi mengulang tidak akan berhasil.
            return bahasa.teks("laporan_dari_sistem" if NAMA_TOOL_OWNER & diizinkan
                               else "laporan_khusus_owner", lang)
        if answer and "(dipotong)" in answer:
            # Model menyalin potongan riwayatnya sendiri, lengkap dengan penanda
            # dari _history_view: "Batas waktu pembayaran …(dipotong)".
            logger.warning("Reply echoed a truncated history line — dropping it")
            return bahasa.teks("ulangi_maksud", lang)
        # Templat N18 hanya benar kalau tagihannya memang ada. Terukur di e2e
        # v12 (25 Okt 2026): "Jl. Melati 3", "diantar", "rumah" yang dikirim di
        # luar checkout dijawab "tidak bisa diubah setelah tagihannya terbit"
        # 9-10 kali per run, padahal nomornya tidak punya pesanan sama sekali.
        if (answer and _DIUBAH_RE.search(answer) and _TAGIHAN_RE.search(answer)
                and await store.get_active_pending(wa_number) is None):
            logger.warning("Reply says the invoice is locked but there is no active order — dropping it")
            return bahasa.teks("ulangi_maksud", lang)
        # Tagihannya ada, tetapi pelanggan meminta cara bayarnya, bukan
        # mengubah apa pun. e2e v12 (30 Okt 2026): "qr nya mana?" saat
        # menunggu pembayaran dijawab "tidak bisa diubah".
        if (answer and _DIUBAH_RE.search(answer) and _TAGIHAN_RE.search(answer)
                and _MINTA_CARA_BAYAR_RE.search(user_text or "")
                and not _UBAH_RE.search(user_text or "")):
            from app.tools.payment_info import resend_payment_method

            logger.warning("Locked-invoice template for a payment-instrument request — resending it")
            return await resend_payment_method.ainvoke({})
        if answer and _TOOLNAME_RE.search(answer):
            logger.warning("Reply mentioned an internal tool name — dropping it")
            return bahasa.teks("ulangi_maksud", lang)
        # v11: kekecewaan dikenali model, bukan daftar kata negatif.
        if (not settings.intent_dari_model and answer and _CERIA_RE.search(answer)
                and text_is_negative(user_text)):
            logger.warning("Cheerful reply to a disappointed message — apologising instead")
            from app.tools.keluhan import send_apology
            return await send_apology.ainvoke({"keluhan": user_text})
        # Hard scope guard: out-of-scope and the model didn't use any on-topic
        # tool -> refuse rather than answer from general knowledge.
        if not rag_context and not answer:
            return _di_luar_cakupan(lang)
        return answer or _di_luar_cakupan(lang)

    # 3) Execute tools; their outputs are the user-facing reply.
    outputs: list[str] = []
    for tc in ai.tool_calls:
        if tc["name"] not in diizinkan:
            # Modelnya tidak diberi definisi tool ini, tapi nama tool bisa saja
            # muncul dari ingatan hasil fine-tuning. Dihentikan di sini juga.
            logger.warning("Tool %s diminta oleh nomor yang tidak berhak",
                           tc["name"] if tc["name"] in NAMA_TOOL_OWNER else "tak dikenal")
            continue
        tool = TOOLS_BY_NAME.get(tc["name"])
        if tool is None:
            logger.warning("LLM requested unknown tool: %s", tc["name"])
            continue
        try:
            if _ctx is not None:
                _ctx.tools_called.append(tc["name"])
            result = await tool.ainvoke(tc["args"])
            outputs.append(str(result))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Tool %s failed: %s", tc["name"], exc)
            outputs.append(bahasa.teks("tool_gagal", lang))

    if not outputs:
        return _clean(ai.content) or _di_luar_cakupan(lang)
    return "\n\n".join(outputs)
