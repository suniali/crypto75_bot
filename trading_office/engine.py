import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional
from django.utils import timezone

from .models import Agent, ApprovalRequest, WorkItem
from .skills.base import SkillResult, skill_registry
from .skills.net_utils import SSL_CONTEXT
from bot_app.models import TelegramUser


class OfficeEngine:
    """موتور هماهنگی ایجنت‌ها، ارجاع کار و ارسال خروجی."""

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

    def _format_gem_preview_line(self, row: Any) -> str:
        if isinstance(row, str):
            return f"• {row.strip()}" if row.strip() else ""
        if not isinstance(row, dict):
            return ""
        symbol = str(row.get("symbol") or row.get("ticker") or row.get("coin") or "").strip()
        name = str(row.get("name") or row.get("title") or "").strip()
        header = (
            f"{name} ({symbol})"
            if (symbol and name and symbol.lower() != name.lower())
            else (symbol or name or "کوین")
        )
        extras: List[str] = []
        for k, lbl in (
            ("network", "شبکه"),
            ("vol_to_mcap_ratio", "حجم/مارکت‌کپ"),
            ("vol_to_mcap", "حجم/مارکت‌کپ"),
            ("price_usd", "قیمت"),
            ("price", "قیمت"),
            ("change_24h_pct", "تغییر ۲۴h (%)"),
            ("score", "امتیاز"),
        ):
            v = row.get(k)
            if v is not None and str(v).strip() != "":
                extras.append(f"{lbl}: {v}")
        return f"• {header}" + (f" — {' | '.join(extras)}" if extras else "")

    def _build_rich_report_preview(
        self,
        work_item: WorkItem,
        merged_params: Dict[str, Any],
        result: SkillResult,
    ) -> str:
        res_data = result.data if isinstance(result.data, dict) else {}
        payload_data = work_item.payload if isinstance(work_item.payload, dict) else {}

        # جمع‌آوری gems از خروجی فعلی، پارامترها یا payload تسک
        gems = None
        for src in (res_data, merged_params, payload_data):
            if isinstance(src.get("gems"), list) and src["gems"]:
                gems = src["gems"]
                break

        # جمع‌آوری داده‌های آن‌چین
        onchain = None
        for src in (res_data, merged_params, payload_data):
            if isinstance(src.get("onchain"), dict) and src["onchain"]:
                onchain = src["onchain"]
                break

        # اگر اسکریپت خودش پیام کامل ساخته و حاوی gems یا onchain است، همان را نگه دار
        for key in ("message_preview", "message", "text", "content", "post", "caption"):
            val = res_data.get(key)
            if isinstance(val, str) and val.strip():
                has_detail = (
                    "•" in val
                    or "outflow" in val.lower()
                    or "inflow" in val.lower()
                    or "funding" in val.lower()
                    or "netflow" in val.lower()
                )
                if has_detail or (not gems and not onchain):
                    return self._sanitize_telegram_text(val)

        sections: List[str] = []

        if gems:
            meta_bits: List[str] = []
            for k, lbl in (
                ("network", "شبکه"),
                ("risk_profile", "ریسک"),
                ("min_vol_to_mcap", "حداقل نسبت"),
            ):
                v = res_data.get(k) or merged_params.get(k) or payload_data.get(k)
                if v is not None and str(v).strip() != "":
                    meta_bits.append(f"{lbl}: {v}")
            header = f"📊 نتایج اسکن ({' | '.join(meta_bits)}):" if meta_bits else "📊 نتایج اسکن:"
            gem_lines = [header]
            for r in gems[:10]:
                line = self._format_gem_preview_line(r)
                if line:
                    gem_lines.append(line)
            sections.append("\n".join(gem_lines))

        if onchain:
            oc_lines = ["⛓ وضعیت آن‌چین:"]
            field_map = (
                ("window", "بازه"),
                ("exchange_netflow", "خالص جریان صرافی"),
                ("funding_rate_pct", "فاندینگ ریت (%)"),
                ("open_interest_change_pct", "تغییر Open Interest (%)"),
                ("whale_activity", "فعالیت نهنگ‌ها"),
            )
            for k, lbl in field_map:
                if k in onchain and onchain[k] is not None and str(onchain[k]).strip() != "":
                    oc_lines.append(f"• {lbl}: {onchain[k]}")
            if len(oc_lines) > 1:
                sections.append("\n".join(oc_lines))

        if sections:
            return self._sanitize_telegram_text("\n\n".join(sections))

        # سایر لیست‌های آیتم در خروجی
        for list_key in ("items", "news", "articles", "results", "headlines", "coins", "opportunities"):
            lst = res_data.get(list_key)
            if isinstance(lst, list) and lst:
                lines = []
                for row in lst[:8]:
                    if isinstance(row, dict):
                        t = (
                            row.get("title")
                            or row.get("headline")
                            or row.get("symbol")
                            or row.get("name")
                            or ""
                        )
                        if t:
                            lines.append(f"• {str(t).strip()}")
                    elif isinstance(row, str) and row.strip():
                        lines.append(f"• {row.strip()}")
                if lines:
                    return self._sanitize_telegram_text("\n".join(lines))

        for fallback_val in (
            result.summary,
            merged_params.get("message_preview"),
            merged_params.get("message"),
            merged_params.get("previous_output"),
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
        work_item.current_agent = agent
        work_item.state = WorkItem.State.IN_PROGRESS
        work_item.save(update_fields=["current_agent", "state", "updated_at"])

        self.set_agent_state(agent, Agent.Status.WORKING, f"اجرای مهارت: {skill_code_name}")
        work_item.append_log(
            event="SKILL_START",
            message=f"{agent.name} شروع به اجرای '{skill_code_name}' کرد.",
            meta={"agent_id": agent.id, "skill": skill_code_name},
        )

        merged_params = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
        if isinstance(params, dict):
            merged_params.update(params)

        skill = skill_registry.get(skill_code_name)
        result = skill.run(context=merged_params, params=merged_params)

        if not result.success:
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.IDLE, "خطا در اجرای مهارت")
            work_item.append_log(
                event="SKILL_ERROR",
                message=result.error or "خطای نامشخص در اجرای مهارت",
                meta={"agent_id": agent.id, "skill": skill_code_name},
            )
            return result

        preview_text = self._build_rich_report_preview(work_item, merged_params, result)
        enriched_data = dict(result.data) if isinstance(result.data, dict) else {"value": result.data}
        enriched_data["message_preview"] = preview_text
        if isinstance(result.data, dict):
            result.data["message_preview"] = preview_text

        payload_dict = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
        payload_dict[skill_code_name] = enriched_data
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
            meta={"agent_id": agent.id, "skill": skill_code_name, "data": enriched_data},
        )

        # اجرای مستقیم ارسال تلگرام بدون نیاز به تایید مدیر
        if skill_code_name == "telegram_channel_publisher":
            res_data = enriched_data if isinstance(enriched_data, dict) else {}
            raw_channel = (
                merged_params.get("channel_id")
                or merged_params.get("chat_id")
                or res_data.get("channel_id")
                or ""
            )
            channel_id = self._resolve_telegram_channel_id(raw_channel)

            rich_msg = self._build_rich_report_preview(
                work_item=work_item,
                merged_params=merged_params,
                result=result,
            )
            enriched_data["channel_id"] = channel_id or str(raw_channel)
            enriched_data["message_preview"] = rich_msg

            payload_dict[skill_code_name] = enriched_data
            payload_dict["channel_id"] = channel_id
            payload_dict["message_preview"] = rich_msg
            work_item.payload = payload_dict
            work_item.save(update_fields=["payload", "updated_at"])

            msg_text = str(rich_msg or "").strip()
            if msg_text:
                try:
                    api_res = self._send_telegram_message(channel_id, msg_text)
                    work_item.append_log(
                        event="DISPATCHED_TELEGRAM",
                        message=f"پیام تلگرام ارسال شد ({channel_id or 'پیش‌فرض'}).",
                        meta={
                            "agent_id": agent.id,
                            "channel_id": channel_id,
                            "message_preview": msg_text,
                            "response": api_res,
                        },
                    )
                except Exception as exc:
                    work_item.append_log(
                        event="DISPATCH_ERROR",
                        message=f"خطا در ارسال پیام تلگرام: {exc}",
                        meta={
                            "agent_id": agent.id,
                            "channel_id": channel_id,
                            "error": str(exc),
                        },
                    )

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

    def _dispatch_approved_action(self, approval: ApprovalRequest) -> None:
        work_item = approval.work_item
        preview = approval.preview_data if isinstance(approval.preview_data, dict) else {}
        item_payload = work_item.payload if isinstance(work_item.payload, dict) else {}

        if approval.action_name == "telegram_channel_publisher":
            raw_channel = (
                preview.get("channel_id")
                or item_payload.get("channel_id")
                or ""
            )
            channel_id = self._resolve_telegram_channel_id(raw_channel)

            merged_ctx: Dict[str, Any] = {**item_payload, **preview}
            synthetic_result = SkillResult(
                success=True,
                summary=str(
                    preview.get("summary")
                    or item_payload.get("summary")
                    or approval.summary
                    or ""
                ),
                data=merged_ctx,
            )

            message = self._build_rich_report_preview(
                work_item=work_item,
                merged_params=merged_ctx,
                result=synthetic_result,
            )

            try:
                api_res = self._send_telegram_message(channel_id, message)
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCHED_TELEGRAM",
                    message=f"پیام تلگرام پس از تایید مدیر ارسال شد ({channel_id or 'پیش‌فرض'}).",
                    meta={
                        "response": api_res,
                        "channel_id": channel_id,
                        "message_preview": message,
                    },
                )
            except Exception as exc:
                work_item.append_log(
                    event="DISPATCH_ERROR",
                    message=f"خطا در ارسال پیام تلگرام پس از تایید: {exc}",
                    meta={"approval_id": approval.id, "channel_id": channel_id},
                )

        elif approval.action_name == "whatsapp_messenger":
            recipient = str(preview.get("recipient") or item_payload.get("recipient") or "").strip()
            message = str(
                preview.get("message_preview")
                or preview.get("message")
                or item_payload.get("message_preview")
                or item_payload.get("message")
                or approval.summary
            )
            try:
                api_res = self._send_whatsapp_message(recipient, message)
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCHED_WHATSAPP",
                    message=f"پیام واتساپ پس از تایید مدیر ارسال شد ({recipient}).",
                    meta={"response": api_res},
                )
            except Exception as exc:
                work_item.append_log(
                    event="DISPATCH_ERROR",
                    message=f"خطا در ارسال پیام واتساپ پس از تایید: {exc}",
                    meta={"approval_id": approval.id},
                )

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
            if agent:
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
