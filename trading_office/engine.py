import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional
from django.utils import timezone

from .models import Agent, ApprovalRequest, WorkItem
from .skills.base import SkillResult, skill_registry
from .skills.net_utils import SSL_CONTEXT
from bot_app.models import TelegramUser


class OfficeEngine:
    """موتور هماهنگی ایجنت‌ها، ارجاع کار و تایید انسانی."""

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

    def _send_telegram_message(self, chat_id: str, text: str) -> Dict[str, Any]:
        token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
        user =  TelegramUser.objects.filter(is_blocked=False).first()
        if not user or not token:
            raise ValueError("TELEGRAM_BOT_TOKEN یا chat_id تنظیم نشده است.")
        
        target_chat = int(user.chat_id)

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

        payload_dict = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
        payload_dict[skill_code_name] = result.data
        work_item.payload = payload_dict
        work_item.save(update_fields=["payload", "updated_at"])

        work_item.append_log(
            event="SKILL_DONE",
            message=result.summary,
            meta={"agent_id": agent.id, "skill": skill_code_name, "data": result.data},
        )

        # اگر مهارت انتشار در تلگرام یا واتساپ اجرا شد و پیام در خروجی/پارامترها بود، مستقیم ارسال شود
        if skill_code_name == "telegram_channel_publisher":
            res_data = result.data if isinstance(result.data, dict) else {}
            channel_id = str(
                merged_params.get("channel_id")
                or merged_params.get("chat_id")
                or res_data.get("channel_id")
                or ""
            ).strip()
            msg_text = str(
                merged_params.get("message")
                or merged_params.get("text")
                or res_data.get("message")
                or res_data.get("message_preview")
                or res_data.get("text")
                or result.summary
                or ""
            ).strip()
            if msg_text:
                try:
                    api_res = self._send_telegram_message(channel_id, msg_text)
                    work_item.append_log(
                        event="DISPATCHED_TELEGRAM",
                        message=f"پیام تلگرام ارسال شد ({channel_id or 'پیش‌فرض'}).",
                        meta={"agent_id": agent.id, "response": api_res},
                    )
                except Exception as exc:
                    work_item.append_log(
                        event="DISPATCH_ERROR",
                        message=f"خطا در ارسال پیام تلگرام: {exc}",
                        meta={"agent_id": agent.id},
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
        preview = approval.preview_data or {}

        if approval.action_name == "telegram_channel_publisher":
            channel_id = str(preview.get("channel_id") or "")
            message = str(
                preview.get("message")
                or preview.get("message_preview")
                or work_item.payload.get("message")
                or approval.summary
            )
            try:
                api_res = self._send_telegram_message(channel_id, message)
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="DISPATCHED_TELEGRAM",
                    message=f"پیام تلگرام پس از تایید مدیر ارسال شد ({channel_id}).",
                    meta={"response": api_res},
                )
            except Exception as exc:
                work_item.append_log(
                    event="DISPATCH_ERROR",
                    message=f"خطا در ارسال پیام تلگرام پس از تایید: {exc}",
                    meta={"approval_id": approval.id},
                )

        elif approval.action_name == "whatsapp_messenger":
            recipient = str(preview.get("recipient") or "")
            message = str(preview.get("message") or work_item.payload.get("message") or approval.summary)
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