"""Single place that collects all LangChain tools exposed to the LLM."""

import logging

from app.core.config import settings
from app.tools import escalate, get_menu as get_menu_mod, payment_status
from app.tools.add_to_cart import add_to_cart
from app.tools.cancel_order import cancel_order
from app.tools.compare_products import compare_products
from app.tools.escalate import escalate_to_admin
from app.tools.get_menu import get_menu
from app.tools.get_product_detail import get_product_detail
from app.tools.keluhan import send_apology
from app.tools.order_status import get_order_status
from app.tools.pay_remaining import pay_remaining
from app.tools.payment_info import resend_payment_method
from app.tools.payment_status import check_payment_status
from app.tools.reports import business_analytics, financial_report
from app.tools.set_language import set_language
from app.tools.update_cart import update_cart
from app.tools.view_cart import check_cart

logger = logging.getLogger(__name__)

# Tool yang boleh dilihat siapa pun yang menyapa nomor toko.
TOOLS_UMUM = [
    get_menu,
    get_product_detail,
    compare_products,
    add_to_cart,
    update_cart,
    check_cart,
    get_order_status,
    check_payment_status,
    resend_payment_method,
    cancel_order,
    escalate_to_admin,
    send_apology,
]

if settings.intent_dari_model:
    # v11: deskripsi diganti salinan, bukan disunting di tempat — v10 dilatih
    # dengan docstring lama dan harus tetap melihatnya selama tombol ini mati.
    def _v11(t, mod):
        return t.model_copy(update={"description": mod.DESKRIPSI_V11})

    TOOLS_UMUM = [
        _v11(get_menu, get_menu_mod) if t is get_menu
        else _v11(check_payment_status, payment_status) if t is check_payment_status
        else _v11(escalate_to_admin, escalate) if t is escalate_to_admin
        else t
        for t in TOOLS_UMUM
    ] + [pay_remaining, set_language]

# Angka bisnis. Hanya Owner yang boleh melihat bahwa ini ada.
TOOLS_OWNER = [
    financial_report,
    business_analytics,
]

ALL_TOOLS = TOOLS_UMUM + TOOLS_OWNER

TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
NAMA_TOOL_OWNER = {t.name for t in TOOLS_OWNER}


async def tools_untuk(wa_number: str) -> list:
    """Tool yang dimuat untuk penelepon ini.

    - Pelanggan biasa: TOOLS_UMUM. Tool Owner tidak cuma ditolak waktu dipanggil,
      definisinya tidak pernah sampai ke model. Kalau ikut dimuat, model 1,7 B
      sesekali menyebut namanya di jawaban ("via tool financial_report"), dan
      pelanggan jadi tahu ada laporan keuangan yang bisa diminta. Penjaga di
      dalam tool-nya tetap ada sebagai lapis kedua.
    - Owner: hanya TOOLS_OWNER. Keputusan Kevin (11 Des 2026): nomor internal
      tidak dipakai memesan (add_to_cart menolaknya sejak 20 Nov), jadi tool
      transaksi dan info pesanan tidak punya guna untuk Owner dan hanya
      menambah pilihan yang bisa salah dipilih model.
    - Admin dan Staff: tidak ada tool. Mereka tidak memesan dan tidak boleh
      melihat angka bisnis. Perintah takeover mereka ditangani escalation.py,
      bukan oleh tool.

    Gagal membaca direktori peran = dianggap pelanggan biasa: kalau ragu, lebih
    baik Owner kehilangan dua tool sebentar daripada angka toko bocor.
    """
    from app.conversation import rbac

    try:
        orang = await rbac.siapa(wa_number)
    except Exception:  # noqa: BLE001 - izin tidak boleh menjatuhkan giliran
        logger.warning("peran tidak terbaca, dianggap pelanggan biasa", exc_info=True)
        return TOOLS_UMUM
    if orang is None:
        return TOOLS_UMUM
    if orang.level <= rbac.OWNER:
        return TOOLS_OWNER
    return []
