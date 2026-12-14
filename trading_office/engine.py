import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional
from django.utils import timezone

from .models import Agent, ApprovalRequest, SkillDefinition, WorkItem
from .skills.base import SkillResult, skill_registry
from .skills.net_utils import SSL_CONTEXT

try:
    from bot_app.models import TelegramUser
except (ImportError, RuntimeError):
    TelegramUser = None


# This prototype is intentionally analysis/paper-only. There is deliberately
# no runtime setting or manager override that can enable broker execution.
PAPER_ONLY_MODE = True
BLOCKED_LIVE_SKILLS = {
    "order_executor",
    "trade_manager",
    "pyramiding_handler",
    "mt5_order_executor",
    "metatrader_executor",
    "place_order",
    "create_order",
    "send_order",
    "execute_order",
}


class OfficeEngine:
    """موتور هماهنگی ایجنت‌ها، ارجاع کار و ثبت خروجی‌های تاییدشده."""

    def set_agent_state(self, agent: Agent, status: str, activity: str = "") -> None:
        agent.status = status
        agent.current_activity = activity
        agent.save(update_fields=["status", "current_activity", "updated_at"])

    def _sanitize_telegram_text(self, raw_text: Any) -> str:
        text = str(raw_text or "").strip()
        if not text:
            return "بروزرسانی جدید از اتاق فرمان"
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text[:3900]

    def _resolve_telegram_channel_id(self, explicit_channel_id: Any) -> str:
        raw = str(explicit_channel_id or "").strip()
        placeholders = {
            "",
            "@your_channel",
            "your_channel",
            "channel_id",
            "@channel_id",
            "none",
            "null",
        }
        if raw.lower() not in placeholders:
            return raw

        if TelegramUser is not None:
            user = TelegramUser.objects.filter(is_blocked=False).order_by("-id").first()
            if user and user.chat_id:
                return str(user.chat_id).strip()
        return ""

    def _send_telegram_message(self, chat_id: str, text: str) -> Dict[str, Any]:
        token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN تنظیم نشده است.")

        resolved = self._resolve_telegram_channel_id(chat_id)
        if not resolved:
            raise ValueError("chat_id / channel_id معتبر یا کاربر فعال تلگرام یافت نشد.")

        target_chat: Any = int(resolved) if resolved.lstrip("-").isdigit() else resolved
        safe_text = self._sanitize_telegram_text(text)
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = urllib.parse.urlencode(
            {
                "chat_id": target_chat,
                "text": safe_text,
                "disable_web_page_preview": "true",
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=15, context=SSL_CONTEXT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _send_whatsapp_message(self, recipient: str, text: str) -> Dict[str, Any]:
        webhook_url = (os.environ.get("WHATSAPP_WEBHOOK_URL") or "").strip()
        api_key = (os.environ.get("WHATSAPP_API_KEY") or "").strip()
        if not webhook_url:
            raise ValueError("WHATSAPP_WEBHOOK_URL تنظیم نشده است.")

        body = json.dumps(
            {"recipient": recipient, "message": self._sanitize_telegram_text(text)},
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(webhook_url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=15, context=SSL_CONTEXT) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {"ok": True}

    def _format_netflow_label(self, val: Any) -> str:
        s = str(val or "").strip().lower()
        mapping = {
            "outflow": "خروج سرمایه از صرافی (مثبت / انباشت)",
            "inflow": "ورود سرمایه به صرافی (احتیاط / عرضه)",
            "neutral": "متعادل / خنثی",
        }
        return mapping.get(s, str(val or "نامشخص"))

    def _format_whale_label(self, val: Any) -> str:
        s = str(val or "").strip().lower()
        mapping = {
            "accumulation": "انباشت فعال نهنگ‌ها 🐋",
            "distribution": "توزیع / فروش نهنگ‌ها ⚠️",
            "neutral": "نرمال",
        }
        return mapping.get(s, str(val or "نامشخص"))

    def _format_gem_preview_line(self, row: Any) -> str:
        if isinstance(row, str):
            return f"  • {row.strip()}" if row.strip() else ""
        if not isinstance(row, dict):
            return ""

        symbol = str(row.get("symbol") or row.get("ticker") or row.get("coin") or "").strip()
        name = str(row.get("name") or row.get("title") or "").strip()
        title = (
            f"{name} ({symbol})"
            if (symbol and name and symbol.lower() != name.lower())
            else (symbol or name or "دارایی")
        )

        price_raw = row.get("price_usd") if row.get("price_usd") is not None else row.get("price")
        price_str = ""
        if price_raw is not None and str(price_raw).strip() != "":
            try:
                p = float(price_raw)
                price_str = f"${p:,.6f}".rstrip("0").rstrip(".") if p < 1 else f"${p:,.4f}".rstrip("0").rstrip(".")
            except (TypeError, ValueError):
                price_str = str(price_raw)

        chg_raw = row.get("change_24h_pct")
        chg_str = ""
        if chg_raw is not None and str(chg_raw).strip() != "":
            try:
                c = float(chg_raw)
                sign = "+" if c > 0 else ""
                chg_str = f"{sign}{c:.2f}%"
            except (TypeError, ValueError):
                chg_str = str(chg_raw)

        ratio_raw = (
            row.get("vol_to_mcap_ratio")
            if row.get("vol_to_mcap_ratio") is not None
            else row.get("vol_to_mcap")
        )
        ratio_str = ""
        if ratio_raw is not None and str(ratio_raw).strip() != "":
            try:
                ratio_str = f"{float(ratio_raw):.3f}"
            except (TypeError, ValueError):
                ratio_str = str(ratio_raw)

        meta_items: List[str] = []
        if price_str:
            meta_items.append(f"قیمت: {price_str}")
        if chg_str:
            meta_items.append(f"۲۴h: {chg_str}")
        if ratio_str:
            meta_items.append(f"نسبت حجم/مارکت‌کپ: {ratio_str}")

        detail_line = f"    └ {' | '.join(meta_items)}" if meta_items else ""
        return f"🔹 <b>{title}</b>" + (f"\n{detail_line}" if detail_line else "")

    def _extract_onchain_data(
        self,
        res_data: Dict[str, Any],
        merged_params: Dict[str, Any],
        payload_data: Dict[str, Any],
        acc_entries: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        for src in (res_data, merged_params, payload_data):
            if not isinstance(src, dict):
                continue
            for key in ("onchain", "onchain_metrics", "metrics", "onchain_data"):
                val = src.get(key)
                if isinstance(val, dict) and val:
                    return dict(val)

        # اگر در دیکشنری تو در تو نبود، کلیدهای مستقیم آن‌چین را بررسی کن
        direct_keys = (
            "window",
            "timeframe",
            "exchange_netflow",
            "netflow",
            "funding_rate_pct",
            "funding_rate",
            "open_interest_change_pct",
            "oi_change_pct",
            "whale_activity",
            "whales",
        )
        for src in (res_data, merged_params, payload_data):
            if isinstance(src, dict):
                picked = {k: src[k] for k in direct_keys if src.get(k) not in (None, "")}
                if picked:
                    return picked

        # بررسی خروجی‌های ثبت‌شده در acc_entries (مثلاً ایجنت آن‌چین)
        for ent in reversed(acc_entries):
            if not isinstance(ent, dict):
                continue
            for k in ("onchain", "onchain_metrics", "metrics", "data"):
                if isinstance(ent.get(k), dict) and ent[k]:
                    return dict(ent[k])

        return {}

    def _build_rich_report_preview(
        self,
        work_item: WorkItem,
        merged_params: Dict[str, Any],
        result: SkillResult,
    ) -> str:
        res_data = result.data if isinstance(result.data, dict) else {}
        payload_data = work_item.payload if isinstance(work_item.payload, dict) else {}

        acc_ctx = (
            merged_params.get("accumulated_context")
            if isinstance(merged_params.get("accumulated_context"), dict)
            else (
                payload_data.get("accumulated_context")
                if isinstance(payload_data.get("accumulated_context"), dict)
                else {}
            )
        )
        acc_entries = acc_ctx.get("entries") if isinstance(acc_ctx.get("entries"), list) else []

        gems = None
        for src in (res_data, merged_params, payload_data, acc_ctx):
            if isinstance(src, dict) and isinstance(src.get("gems"), list) and src["gems"]:
                gems = src["gems"]
                break

        onchain = self._extract_onchain_data(res_data, merged_params, payload_data, acc_entries)

        blocks: List[str] = ["⚡️ <b>گزارش هوشمند اتاق فرمان</b>"]

        network = res_data.get("network") or merged_params.get("network") or payload_data.get("network")
        risk = (
            res_data.get("risk_profile")
            or merged_params.get("risk_profile")
            or payload_data.get("risk_profile")
        )
        net_label = "همه شبکه‌ها" if str(network).lower() == "all" else str(network or "—")
        risk_label = {
            "balanced": "متعادل",
            "conservative": "محافظه‌کارانه",
            "aggressive": "تهاجمی",
        }.get(str(risk or "").lower(), str(risk or "—"))

        if gems or onchain or acc_entries:
            blocks.append(f"🌐 شبکه: <code>{net_label}</code>  |  ⚖️ ریسک: <code>{risk_label}</code>")

        if gems:
            gem_block = ["\n💎 <b>فرصت‌های برتر اسکن‌شده:</b>"]
            for row in gems[:8]:
                formatted = self._format_gem_preview_line(row)
                if formatted:
                    gem_block.append(formatted)
            blocks.append("\n".join(gem_block))

        if onchain:
            oc_block = ["\n⛓ <b>تحلیل وضعیت آن‌چین:</b>"]

            win = onchain.get("window") or onchain.get("timeframe")
            if win not in (None, ""):
                oc_block.append(f"  • بازه زمانی: <code>{win}</code>")

            netflow = onchain.get("exchange_netflow") if onchain.get("exchange_netflow") is not None else onchain.get("netflow")
            if netflow not in (None, ""):
                oc_block.append(f"  • جریان صرافی: {self._format_netflow_label(netflow)}")

            funding = onchain.get("funding_rate_pct") if onchain.get("funding_rate_pct") is not None else onchain.get("funding_rate")
            if funding not in (None, ""):
                oc_block.append(f"  • فاندینگ ریت: <code>{funding}%</code>")

            oi_chg = (
                onchain.get("open_interest_change_pct")
                if onchain.get("open_interest_change_pct") is not None
                else onchain.get("oi_change_pct")
            )
            if oi_chg not in (None, ""):
                oc_block.append(f"  • تغییر Open Interest: <code>{oi_chg}%</code>")

            whales = onchain.get("whale_activity") if onchain.get("whale_activity") is not None else onchain.get("whales")
            if whales not in (None, ""):
                oc_block.append(f"  • فعالیت نهنگ‌ها: {self._format_whale_label(whales)}")

            # هر فیلد اضافی دیگری که ایجنت آن‌چین برگردانده باشد
            known_keys = {
                "window", "timeframe",
                "exchange_netflow", "netflow",
                "funding_rate_pct", "funding_rate",
                "open_interest_change_pct", "oi_change_pct",
                "whale_activity", "whales",
            }
            for k, v in onchain.items():
                if k not in known_keys and v not in (None, "", {}, []):
                    oc_block.append(f"  • {k}: <code>{v}</code>")

            summary_notes: List[str] = []
            if str(netflow or "").lower() == "outflow":
                summary_notes.append("خروج کوین از صرافی‌ها فشار فروش فوری را کاهش می‌دهد")
            elif str(netflow or "").lower() == "inflow":
                summary_notes.append("ورود کوین به صرافی‌ها می‌تواند فشار عرضه ایجاد کند")

            if str(whales or "").lower() == "accumulation":
                summary_notes.append("نهنگ‌ها در فاز انباشت هستند")
            elif str(whales or "").lower() == "distribution":
                summary_notes.append("نهنگ‌ها در فاز توزیع هستند")

            if summary_notes:
                oc_block.append(f"\n💡 <b>برداشت سریع:</b> {' و '.join(summary_notes)}.")

            if len(oc_block) > 1:
                blocks.append("\n".join(oc_block))

        if acc_entries:
            agg_block = ["\n🧩 <b>جمع‌بندی مرحله‌به‌مرحله ایجنت‌ها:</b>"]
            seen_texts = set()
            for ent in acc_entries:
                if not isinstance(ent, dict):
                    continue
                ag_label = str(ent.get("agent_name") or ent.get("skill_code") or "ایجنت").strip()
                txt = str(ent.get("text") or "").strip()
                if txt and txt not in seen_texts:
                    seen_texts.add(txt)
                    agg_block.append(f"• <b>{ag_label}:</b>\n{txt}")
            if len(agg_block) > 1:
                blocks.append("\n".join(agg_block))

        if len(blocks) > 1:
            return self._sanitize_telegram_text("\n".join(blocks))

        for fallback_val in (
            res_data.get("message_preview"),
            result.summary,
            merged_params.get("message_preview"),
            merged_params.get("message"),
            work_item.title,
        ):
            if isinstance(fallback_val, str) and fallback_val.strip():
                return self._sanitize_telegram_text(fallback_val)

        return self._sanitize_telegram_text("بروزرسانی جدید از اتاق فرمان")
    
    def execute_skill(
        self,
        work_item: WorkItem,
        agent: Agent,
        skill_code_name: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """Run one registered skill and persist its result.

        Skills that require manager approval are allowed to prepare a draft,
        but their external side effect is held until the manager approves it.
        """
        normalized_skill_name = str(skill_code_name or "").strip().lower()
        try:
            skill = skill_registry.get(normalized_skill_name)
        except KeyError as exc:
            result = SkillResult(
                success=False,
                summary="مهارت انتخاب‌شده در رجیستری فعال نیست.",
                error=str(exc),
            )
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.IDLE, "مهارت ناشناخته")
            work_item.append_log("SKILL_ERROR", result.summary, {"skill": normalized_skill_name})
            return result

        # The database record is the operational allow-list. A skill disabled in
        # the admin database must not remain executable merely because its Python
        # class is still imported into the registry.
        skill_definition = SkillDefinition.objects.filter(code_name=normalized_skill_name).first()
        if skill_definition is None or not skill_definition.is_enabled:
            result = SkillResult(
                success=False,
                summary="مهارت در تنظیمات اتاق فرمان فعال نیست.",
                error="تعریف مهارت در دیتابیس وجود ندارد یا غیرفعال شده است؛ ابتدا همگام‌سازی و فعال‌سازی را انجام دهید.",
            )
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.IDLE, "مهارت غیرفعال است")
            work_item.append_log(
                event="SKILL_DISABLED",
                message=result.error,
                meta={"agent_id": agent.id, "skill": normalized_skill_name},
            )
            return result

        skill_category = str(
            getattr(skill, "category", None) or skill_definition.category or "general"
        ).lower()
        if PAPER_ONLY_MODE and (
            normalized_skill_name in BLOCKED_LIVE_SKILLS
            or skill_category in {"execution", "broker_execution", "order_execution"}
            or str(skill_definition.category or "").lower() in {"execution", "broker_execution", "order_execution"}
        ):
            result = SkillResult(
                success=False,
                summary="اجرای سفارش زنده در نسخه آزمایشی مسدود است.",
                error="این اتاق فرمان فقط برای تحلیل و شبیه‌سازی است؛ هیچ سفارش یا دستوری به MT5 یا صرافی ارسال نمی‌شود.",
            )
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.IDLE, "اجرای زنده مسدود شد")
            work_item.append_log(
                event="LIVE_TRADING_BLOCKED",
                message=result.error,
                meta={"agent_id": agent.id, "skill": normalized_skill_name},
            )
            return result

        work_item.current_agent = agent
        work_item.state = WorkItem.State.IN_PROGRESS
        work_item.save(update_fields=["current_agent", "state", "updated_at"])
        self.set_agent_state(agent, Agent.Status.WORKING, f"اجرای مهارت: {normalized_skill_name}")
        work_item.append_log(
            event="SKILL_START",
            message=f"{agent.name} شروع به اجرای '{normalized_skill_name}' کرد.",
            meta={"agent_id": agent.id, "skill": normalized_skill_name},
        )

        merged_params = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
        if isinstance(params, dict):
            merged_params.update(params)

        result = skill.run(context=merged_params, params=merged_params)
        if not result.success:
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.IDLE, "خطا در اجرای مهارت")
            work_item.append_log(
                event="SKILL_ERROR",
                message=result.error or "خطای نامشخص در اجرای مهارت",
                meta={"agent_id": agent.id, "skill": normalized_skill_name},
            )
            return result

        preview_text = self._build_rich_report_preview(work_item, merged_params, result)
        enriched_data = dict(result.data) if isinstance(result.data, dict) else {"value": result.data}
        enriched_data["message_preview"] = preview_text
        result.data = enriched_data

        payload_dict = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
        payload_dict[normalized_skill_name] = enriched_data
        payload_dict["message_preview"] = preview_text
        if isinstance(enriched_data.get("gems"), list) and enriched_data["gems"]:
            payload_dict["gems"] = enriched_data["gems"]
        elif isinstance(merged_params.get("gems"), list) and merged_params["gems"]:
            payload_dict["gems"] = merged_params["gems"]
        work_item.payload = payload_dict
        work_item.save(update_fields=["payload", "updated_at"])
        work_item.append_log(
            event="SKILL_DONE",
            message=result.summary,
            meta={"agent_id": agent.id, "skill": normalized_skill_name, "data": enriched_data},
        )

        db_requires_approval = bool(skill_definition.requires_approval)
        requires_approval = bool(getattr(skill, "requires_approval", False) or db_requires_approval)
        if requires_approval:
            approval = ApprovalRequest.objects.filter(
                work_item=work_item,
                decision=ApprovalRequest.Decision.PENDING,
            ).first()
            if approval is None:
                approval = ApprovalRequest.objects.create(
                    work_item=work_item,
                    requested_by=agent,
                    action_name=normalized_skill_name,
                    summary=result.summary or f"خروجی مهارت {normalized_skill_name} آماده بررسی است.",
                    preview_data={
                        "skill_code": normalized_skill_name,
                        "params": merged_params,
                        "result_data": enriched_data,
                        "summary": result.summary,
                    },
                )
            work_item.state = WorkItem.State.WAITING_APPROVAL
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.WAITING_APPROVAL, "در انتظار تایید مدیر")
            work_item.append_log(
                event="APPROVAL_REQUESTED",
                message=f"خروجی {normalized_skill_name} روی میز مدیریت قرار گرفت.",
                meta={"approval_id": approval.id, "agent_id": agent.id, "skill": normalized_skill_name},
            )
            return result

        work_item.state = WorkItem.State.COMPLETED
        work_item.save(update_fields=["state", "updated_at"])
        self.set_agent_state(agent, Agent.Status.IDLE, "آماده کار بعدی")
        return result

    def handoff_work(
        self,
        work_item: WorkItem,
        from_agent: Agent,
        to_agent: Agent,
        note: str = "",
    ) -> None:
        self.set_agent_state(from_agent, Agent.Status.HANDOFF, f"ارجاع به {to_agent.name}")
        work_item.current_agent = to_agent
        work_item.state = WorkItem.State.IN_PROGRESS
        work_item.save(update_fields=["current_agent", "state", "updated_at"])

        work_item.append_log(
            event="HANDOFF",
            message=note or f"کار از {from_agent.name} به {to_agent.name} ارجاع شد.",
            meta={"from_agent_id": from_agent.id, "to_agent_id": to_agent.id},
        )

        self.set_agent_state(from_agent, Agent.Status.IDLE, "منتظر کار جدید")
        self.set_agent_state(to_agent, Agent.Status.IDLE, f"دریافت کار از {from_agent.name}")

    def send_to_manager_approval(
        self,
        work_item: WorkItem,
        agent: Agent,
        action_name: str,
        summary: str,
        preview_data: Optional[Dict[str, Any]] = None,
    ) -> ApprovalRequest:
        approval = ApprovalRequest.objects.create(
            work_item=work_item,
            requested_by=agent,
            action_name=action_name,
            summary=summary,
            preview_data=preview_data or {},
        )
        work_item.state = WorkItem.State.WAITING_APPROVAL
        work_item.save(update_fields=["state", "updated_at"])
        self.set_agent_state(agent, Agent.Status.WAITING_APPROVAL, "در انتظار تایید مدیر")
        work_item.append_log(
            event="APPROVAL_REQUESTED",
            message=f"درخواست تایید '{action_name}' توسط {agent.name} به میز مدیریت ارسال شد.",
            meta={
                "approval_id": approval.id,
                "from_agent_id": agent.id,
                "to_agent_id": agent.id,
            },
        )
        return approval

    def _dispatch_approved_action(self, approval: ApprovalRequest) -> bool:
        """Dispatch only explicitly supported post-approval notifications.

        Broker/MT5 actions are never dispatched by this prototype.
        Returns True when an external notification was attempted.
        """
        work_item = approval.work_item
        preview = approval.preview_data if isinstance(approval.preview_data, dict) else {}
        item_payload = work_item.payload if isinstance(work_item.payload, dict) else {}
        # A manager_gate approves continuation only. It must never dispatch a
        # notification inferred from preview_data; a separate approval attached
        # to the actual publisher skill is required for the external side effect.
        if approval.action_name == "manager_gate":
            return False

        skill_code = str(preview.get("skill_code") or approval.action_name or "").lower()
        if skill_code != str(approval.action_name or "").lower():
            return False
        result_data = preview.get("result_data") if isinstance(preview.get("result_data"), dict) else {}
        params = preview.get("params") if isinstance(preview.get("params"), dict) else {}
        merged_ctx: Dict[str, Any] = {**item_payload, **params, **result_data}

        if skill_code in BLOCKED_LIVE_SKILLS or skill_code in {
            "order_executor", "mt5_order_executor", "metatrader_executor"
        }:
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            work_item.append_log(
                event="LIVE_TRADING_BLOCKED",
                message="درخواست اجرای سفارش زنده حتی پس از تایید مدیر نیز در نسخه آزمایشی اجرا نشد.",
                meta={"approval_id": approval.id, "action": skill_code},
            )
            return False

        if skill_code == "telegram_channel_publisher":
            raw_channel = merged_ctx.get("channel_id") or merged_ctx.get("chat_id") or ""
            channel_id = self._resolve_telegram_channel_id(raw_channel)
            synthetic_result = SkillResult(
                success=True,
                summary=str(merged_ctx.get("summary") or approval.summary or ""),
                data=merged_ctx,
            )
            message = str(
                merged_ctx.get("message")
                or merged_ctx.get("message_preview")
                or self._build_rich_report_preview(work_item, merged_ctx, synthetic_result)
            ).strip()
            try:
                api_res = self._send_telegram_message(channel_id, message)
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCHED_TELEGRAM",
                    message=f"پیام تلگرام پس از تایید مدیر ارسال شد ({channel_id or 'پیش‌فرض'}).",
                    meta={"approval_id": approval.id, "response": api_res, "channel_id": channel_id, "message_preview": message},
                )
            except Exception as exc:
                work_item.state = WorkItem.State.FAILED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCH_ERROR",
                    message=f"خطا در ارسال پیام تلگرام پس از تایید: {exc}",
                    meta={"approval_id": approval.id, "channel_id": channel_id, "error": str(exc)},
                )
            return True

        if skill_code == "whatsapp_messenger":
            recipient = str(merged_ctx.get("recipient") or "").strip()
            message = str(merged_ctx.get("message") or merged_ctx.get("message_preview") or approval.summary or "").strip()
            try:
                api_res = self._send_whatsapp_message(recipient, message)
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCHED_WHATSAPP",
                    message=f"پیام واتساپ پس از تایید مدیر ارسال شد ({recipient}).",
                    meta={"approval_id": approval.id, "response": api_res},
                )
            except Exception as exc:
                work_item.state = WorkItem.State.FAILED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCH_ERROR",
                    message=f"خطا در ارسال پیام واتساپ پس از تایید: {exc}",
                    meta={"approval_id": approval.id, "error": str(exc)},
                )
            return True

        return False

    def resolve_approval(
        self,
        approval: ApprovalRequest,
        approved: bool,
        manager_note: str = "",
    ) -> WorkItem:
        approval.decision = (
            ApprovalRequest.Decision.APPROVED if approved else ApprovalRequest.Decision.REJECTED
        )
        approval.manager_note = manager_note
        approval.decided_at = timezone.now()
        approval.save(update_fields=["decision", "manager_note", "decided_at"])

        work_item = approval.work_item
        agent = approval.requested_by
        if approved:
            work_item.state = WorkItem.State.APPROVED
            work_item.save(update_fields=["state", "updated_at"])
            work_item.append_log(
                event="APPROVED",
                message=f"مدیر درخواست #{approval.id} را تایید کرد.",
                meta={"approval_id": approval.id, "note": manager_note},
            )
            self._dispatch_approved_action(approval)
            # A manager_gate approval is resumed by the API layer. Other
            # approved drafts without a dispatch action are simply completed.
            if approval.action_name != "manager_gate" and work_item.state == WorkItem.State.APPROVED:
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
            if agent and work_item.state != WorkItem.State.WAITING_APPROVAL:
                self.set_agent_state(agent, Agent.Status.IDLE, "تایید مدیر دریافت شد")
        else:
            work_item.state = WorkItem.State.REJECTED
            work_item.save(update_fields=["state", "updated_at"])
            work_item.append_log(
                event="REJECTED",
                message=f"مدیر درخواست #{approval.id} را رد کرد.",
                meta={"approval_id": approval.id, "note": manager_note},
            )
            if agent:
                self.set_agent_state(agent, Agent.Status.IDLE, "درخواست توسط مدیر رد شد")
        return work_item


office_engine = OfficeEngine()
