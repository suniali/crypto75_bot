from typing import Any, Dict, Optional
from django.utils import timezone

from .models import Agent, ApprovalRequest, WorkItem
from .skills.base import SkillResult, skill_registry


class OfficeEngine:
    """موتور هماهنگی ایجنت‌ها، ارجاع کار و تایید انسانی."""

    def set_agent_state(self, agent: Agent, status: str, activity: str = "") -> None:
        agent.status = status
        agent.current_activity = activity
        agent.save(update_fields=["status", "current_activity", "updated_at"])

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

        skill = skill_registry.get(skill_code_name)
        result = skill.run(context=work_item.payload, params=params or {})

        if not result.success:
            work_item.state = WorkItem.State.FAILED
            work_item.save(update_fields=["state", "updated_at"])
            self.set_agent_state(agent, Agent.Status.IDLE, "خطا در اجرای مهارت")
            work_item.append_log(
                event="SKILL_ERROR",
                message=result.error or "خطای نامشخص در اجرای مهارت",
                meta={"skill": skill_code_name},
            )
            return result

        # ذخیره خروجی مهارت در payload کار
        work_item.payload[skill_code_name] = result.data
        work_item.save(update_fields=["payload", "updated_at"])

        work_item.append_log(
            event="SKILL_DONE",
            message=result.summary,
            meta={"skill": skill_code_name, "data": result.data},
        )

        # اگر مهارت نیاز به تایید مدیر داشته باشد، کار متوقف و روی میز مدیر گذاشته می‌شود
        if skill.requires_approval:
            self.send_to_manager_approval(
                work_item=work_item,
                agent=agent,
                action_name=skill.name,
                summary=result.summary,
                preview_data=result.data,
            )
        else:
            self.set_agent_state(agent, Agent.Status.IDLE, "آماده کار بعدی")

        return result

    def handoff_work(
        self,
        work_item: WorkItem,
        from_agent: Agent,
        to_agent: Agent,
        note: str = "",
    ) -> None:
        """ارجاع پرونده از یک ایجنت به ایجنت دیگر."""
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
        """ارجاع درخواست به میز مدیریت برای تایید یا رد."""
        work_item.state = WorkItem.State.WAITING_APPROVAL
        work_item.save(update_fields=["state", "updated_at"])

        self.set_agent_state(
            agent, Agent.Status.WAITING_APPROVAL, "منتظر تایید روی میز مدیریت"
        )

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
            meta={"approval_id": approval.id},
        )
        return approval

    def resolve_approval(
        self,
        approval: ApprovalRequest,
        approved: bool,
        manager_note: str = "",
    ) -> WorkItem:
        """ثبت تصمیم مدیر (تایید یا رد) روی درخواست."""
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