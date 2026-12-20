import asyncio
import logging
import html
import io
import os

from decouple import config
from telegram import Bot, Update
from telegram.ext import ContextTypes
from telegram.request import HTTPXRequest

from bot_app.utils.keyboard_helper import MAIN_KEYBOARD
from nds_bot.nds_engine import Direction, NDSSignal
from bot_app.services.chart_service import build_signal_chart_png
from bot_app.models import TelegramUser

logger = logging.getLogger(__name__)

request_config = HTTPXRequest(connection_pool_size=8, read_timeout=10.0, connect_timeout=10.0)
bot = Bot(token=config("TELEGRAM_BOT_TOKEN"), request=request_config)


async def security_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = await TelegramUser.objects.filter(is_blocked=False).afirst()
    if not user or update.effective_user.id != user.chat_id:
        user_id = update.effective_user.id if update.effective_user else "Unknown"
        logger.warning(f"⚠️ Unauthorized access attempt by user ID: {user_id}")
        if update.message:
            await update.message.reply_text("⛔ Access Denied.")
        return False
    return True


def _fmt_price(val, default: str = "-") -> str:
    if val is None or val == "":
        return default
    try:
        num = float(val)
        if num != num:  # NaN
            return default
        formatted = f"{num:.5f}".rstrip("0").rstrip(".")
        return formatted if formatted else "0"
    except (TypeError, ValueError):
        return html.escape(str(val))


def _fmt_bool_badge(val: bool | None) -> str:
    if val is True:
        return "✅"
    if val is False:
        return "❌"
    return "➖"


def _resolve_confirmations(conf: dict) -> dict[str, bool | None]:
    keys = (
        "htf_armed",
        "micro_123_sequence",
        "lows_above_origin",
        "origin_after_htf_anchor",
        "price_in_zone",
        "sequence_ok",
        "low_volume_spike",
        "poly_flag",
        "reward_risk_ok",
        "dva_lot_ok",
    )
    return {k: conf.get(k) for k in keys if k in conf}


def build_nds_message(sig: NDSSignal | dict) -> str:
    if isinstance(sig, dict):
        features = sig.get("features") or {}
        conf = features.get("confirmations") or sig.get("confirmations") or {}
        action = str(sig.get("action") or features.get("side") or features.get("nds_direction") or "BUY").upper()
        side_fa = "لانگ (خرید)" if action in ("BUY", "LONG", "1", "+1") else "شورت (فروش)"
        symbol = sig.get("symbol") or features.get("symbol") or "-"
        timeframe = sig.get("timeframe") or features.get("timeframe") or "1Min"
        entry = features.get("entry_price", features.get("entry", sig.get("entry_price", "-")))
        stop = features.get("stop_loss", features.get("sl", sig.get("stop_loss", "-")))
        target = features.get("take_profit", features.get("tp_z", sig.get("take_profit_z", "-")))
        hook = features.get("hook_type") or sig.get("hook_type") or "-"
        seq_ok = conf.get("sequence_ok")
        poly_ok = conf.get("poly_flag")
        rr_ok = conf.get("reward_risk_ok")
        return (
            f"ستاپ {side_fa} روی {html.escape(str(symbol))} [{html.escape(str(timeframe))}] | "
            f"هوک: {html.escape(str(hook))} | "
            f"ورود: {_fmt_price(entry)}، حد ضرر: {_fmt_price(stop)}، حد سود: {_fmt_price(target)} | "
            f"توالی: {_fmt_bool_badge(seq_ok)} | پرچم: {_fmt_bool_badge(poly_ok)} | R:R: {_fmt_bool_badge(rr_ok)}"
        )

    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    conf = sig.confirmations or {}
    return (
        f"ستاپ {side_fa} روی {sig.symbol} [{sig.timeframe}] | "
        f"هوک: {sig.hook_type or '-'} | "
        f"ورود: {sig.entry_price:.5f}، حد ضرر: {sig.stop_loss:.5f}، حد سود: {sig.take_profit_z:.5f} | "
        f"توالی: {_fmt_bool_badge(conf.get('sequence_ok'))} | "
        f"پرچم: {_fmt_bool_badge(conf.get('poly_flag'))} | "
        f"R:R: {_fmt_bool_badge(conf.get('reward_risk_ok'))}"
    )


def build_nds_m30_message(signal_data: dict) -> str:
    f = signal_data.get("features") or {}
    conf = f.get("confirmations") or signal_data.get("confirmations") or {}
    mm = f.get("math_metrics") or signal_data.get("math_metrics") or {}
    dva = f.get("dva_risk") or {}
    ann = f.get("chart_annotations") or signal_data.get("chart_annotations") or {}

    armed = ann.get("armed") if isinstance(ann.get("armed"), dict) else {}
    preds = ann.get("predictions") if isinstance(ann.get("predictions"), dict) else {}
    poly_flag = ann.get("poly_flag") if isinstance(ann.get("poly_flag"), dict) else {}
    geo = ann.get("geometry") if isinstance(ann.get("geometry"), dict) else {}
    vec = geo.get("vector") if isinstance(geo.get("vector"), dict) else {}
    targets = ann.get("targets") if isinstance(ann.get("targets"), list) else (f.get("targets") or signal_data.get("targets") or [])

    symbol = html.escape(str(signal_data.get("symbol") or f.get("symbol") or ""))
    side_raw = str(signal_data.get("action") or f.get("side") or f.get("nds_direction") or "").upper()
    if side_raw in ("BUY", "LONG", "1", "+1"):
        side_label = "🟢 خرید (LONG)"
    elif side_raw in ("SELL", "SHORT", "-1"):
        side_label = "🔴 فروش (SHORT)"
    else:
        side_label = html.escape(side_raw or "N/A")

    timeframe = html.escape(str(signal_data.get("timeframe") or f.get("timeframe") or "1Min"))
    hook_type = html.escape(str(f.get("hook_type") or armed.get("kind") or signal_data.get("hook_type") or "-"))

    entry = _fmt_price(f.get("entry_price") if f.get("entry_price") is not None else f.get("entry", signal_data.get("entry_price")))
    sl = _fmt_price(f.get("stop_loss") if f.get("stop_loss") is not None else f.get("sl", signal_data.get("stop_loss")))
    tp = _fmt_price(f.get("take_profit") if f.get("take_profit") is not None else f.get("tp_z", signal_data.get("take_profit_z")))
    if entry == "-" or sl == "-":
        raise ValueError("سیگنال فاقد Entry یا SL معتبر است.")

    rr = _fmt_price(f.get("rr", signal_data.get("risk_reward")))
    vol = _fmt_price(signal_data.get("calculated_volume") or dva.get("lot_size") or f.get("lot_size"), "0")
    log_id = html.escape(str(signal_data.get("log_id") or signal_data.get("id") or "N/A"))

    # متریک‌های ریاضی نسخه جدید nds_engine.py
    z_lo = _fmt_price(mm.get("zone_lo", armed.get("zone_lo")))
    z_hi = _fmt_price(mm.get("zone_hi", armed.get("zone_hi")))
    t864_a = _fmt_price(preds.get("terminal_864_A"))
    t864_b = _fmt_price(preds.get("terminal_864_B"))
    c_macro = _fmt_price(mm.get("c_macro"))
    r_macro = _fmt_price(mm.get("r_macro"))
    eps_vol = _fmt_price(mm.get("eps_vol"))
    s_t = _fmt_price(mm.get("S_t", vec.get("Symmetry")))
    p_int = _fmt_price(mm.get("interval_probability"))
    l_star = _fmt_price(mm.get("L_star_length", vec.get("Length")))
    vel = _fmt_price(mm.get("L_star_velocity", vec.get("Velocity")))
    dur = _fmt_price(mm.get("L_star_duration", vec.get("Duration")))
    poly_peak = _fmt_price(poly_flag.get("peak_value", mm.get("poly_peak")))

    notes_list = f.get("analysis_log") or signal_data.get("notes") or []
    summary_note = html.escape(str(notes_list[0])) if isinstance(notes_list, list) and notes_list else "-"

    # چک‌لیست واقعی nds_engine.py
    c_map = _resolve_confirmations(conf)
    check_line_1 = (
        f"HTF {_fmt_bool_badge(c_map.get('htf_armed'))} · "
        f"123F {_fmt_bool_badge(c_map.get('micro_123_sequence'))} · "
        f"L>L0 {_fmt_bool_badge(c_map.get('lows_above_origin'))} · "
        f"Zone {_fmt_bool_badge(c_map.get('price_in_zone'))}"
    )
    check_line_2 = (
        f"Seq {_fmt_bool_badge(c_map.get('sequence_ok'))} · "
        f"Vol {_fmt_bool_badge(c_map.get('low_volume_spike'))} · "
        f"Poly {_fmt_bool_badge(c_map.get('poly_flag'))} · "
        f"R:R {_fmt_bool_badge(c_map.get('reward_risk_ok'))} · "
        f"Lot {_fmt_bool_badge(c_map.get('dva_lot_ok'))}"
    )

    lines = [
        f"<b>{symbol}</b> • {side_label} • <code>{timeframe}</code> • هوک <code>{hook_type}</code>",
        "────────────────────",
        f"ورود: <code>{entry}</code>  |  SL: <code>{sl}</code>  |  TP: <code>{tp}</code>",
        f"R:R: <code>{rr}</code>  |  حجم: <code>{vol}</code> لوت  |  <code>#{log_id}</code>",
    ]
    if z_lo != "-" and z_hi != "-":
        lines.append(f"ناحیه Armed: <code>[{z_lo} - {z_hi}]</code>")
    if t864_a != "-" or t864_b != "-":
        lines.append(f"تراز 86.4%: A=<code>{t864_a}</code> | B=<code>{t864_b}</code>")
    lines.append(
        f"📐 C_macro: <code>{c_macro}</code> | R_macro: <code>{r_macro}</code> | ε_vol: <code>{eps_vol}</code>"
    )
    lines.append(
        f"🧭 L*: <code>{l_star}</code> | V: <code>{vel}</code> | Dur: <code>{dur}</code> | S_t: <code>{s_t}</code> | P_int: <code>{p_int}</code>"
    )
    if poly_peak != "-":
        lines.append(f"🚩 PolyFlag Peak: <code>{poly_peak}</code>")

    if targets:
        t_parts = []
        for t in targets:
            if isinstance(t, dict):
                t_parts.append(f"{html.escape(str(t.get('label', 'T')))}: <code>{_fmt_price(t.get('price'))}</code>")
        if t_parts:
            lines.append("🎯 تارگت‌ها: " + " | ".join(t_parts[:4]))

    lines.extend([
        "چک‌لیست: " + check_line_1,
        "تاییدها: " + check_line_2,
        f"📝 <i>{summary_note}</i>",
    ])
    return "
".join(lines)


def _load_engine_chart_bytes(signal_data: dict) -> bytes | None:
    f = signal_data.get("features") or {}
    ann = f.get("chart_annotations") or {}
    path = (
        signal_data.get("chart_image_path")
        or f.get("chart_image_path")
        or ann.get("chart_image_path")
    )
    if path and os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except OSError as exc:
            logger.warning("Failed reading engine chart %s: %s", path, exc)
    return None


def try_send_nds_signal(signal_data: dict) -> tuple:
    try:
        message = build_nds_m30_message(signal_data)
        chart_bytes = _load_engine_chart_bytes(signal_data) or build_signal_chart_png(signal_data)
        if chart_bytes:
            return asyncio.run(_try_send_photo_async(chart_bytes, caption=message, reply_markup=MAIN_KEYBOARD))
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except ValueError as ve:
        logger.warning("Skipped incomplete NDS signal: %s", ve)
        return False, None, str(ve)
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


async def _try_send_async(message: str, reply_markup=None) -> tuple:
    try:
        user = await TelegramUser.objects.filter(is_blocked=False).afirst()
        if not user:
            return False, None, "No active user found"
        msg = await bot.send_message(
            chat_id=user.chat_id,
            text=message,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return True, msg.message_id, None
    except Exception as e:
        return False, None, str(e)


def try_send_signal(signal_data: dict) -> tuple:
    try:
        message = build_nds_message(signal_data)
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


def try_send_text(text: str) -> tuple:
    try:
        return asyncio.run(_try_send_async(html.escape(text)))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


def try_send_photo(photo_bytes: bytes, caption: str) -> tuple:
    try:
        return asyncio.run(_try_send_photo_async(photo_bytes, caption=caption, reply_markup=MAIN_KEYBOARD))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


async def _try_send_photo_async(photo_bytes: bytes, caption: str, reply_markup=None) -> tuple:
    try:
        user = await TelegramUser.objects.filter(is_blocked=False).afirst()
        if not user:
            return False, None, "No active user found"
        bio = io.BytesIO(photo_bytes)
        bio.name = "nds_signal_chart.png"
        msg = await bot.send_photo(
            chat_id=user.chat_id,
            photo=bio,
            caption=caption[:1024],
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return True, msg.message_id, None
    except Exception as e:
        return False, None, str(e)
