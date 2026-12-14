from unittest.mock import patch

from django.test import TestCase

from .engine import OfficeEngine
from .models import Agent, ApprovalRequest, Desk, SkillDefinition, WorkItem
from .skills import skill_registry
from .skills.base import BaseSkill, SkillResult
from .api_views import _reconcile_stuck_agent_status


class TradingOfficeSafetyTests(TestCase):
    def setUp(self):
        self.desk = Desk.objects.create(name="Test desk")
        self.agent = Agent.objects.create(
            name="Test agent",
            role_title="Tester",
            desk=self.desk,
            status=Agent.Status.IDLE,
        )
        self.engine = OfficeEngine()

    def _register_temporary_skill(self, skill_class):
        skill_registry.register(skill_class)
        self.addCleanup(lambda: skill_registry._skills.pop(skill_class.name, None))

    def test_execution_category_is_blocked_in_paper_only_mode(self):
        class UnsafeExecutorSkill(BaseSkill):
            name = "test_fake_order_executor"
            title = "Unsafe executor test"
            category = "execution"

            def execute(self, context, params):
                raise AssertionError("An execution skill must never run in paper-only mode")

        self._register_temporary_skill(UnsafeExecutorSkill)
        SkillDefinition.objects.create(
            code_name=UnsafeExecutorSkill.name,
            title=UnsafeExecutorSkill.title,
            category="execution",
            is_enabled=True,
        )
        item = WorkItem.objects.create(title="Must not execute", current_agent=self.agent)

        result = self.engine.execute_skill(item, self.agent, UnsafeExecutorSkill.name, {})

        item.refresh_from_db()
        self.assertFalse(result.success)
        self.assertEqual(item.state, WorkItem.State.FAILED)
        self.assertTrue(any(row.get("event") == "LIVE_TRADING_BLOCKED" for row in item.output_log))

    def test_disabled_skill_is_rejected_by_engine(self):
        class DisabledSkill(BaseSkill):
            name = "test_disabled_skill"
            title = "Disabled skill test"

            def execute(self, context, params):
                return SkillResult(success=True, summary="Should not execute")

        self._register_temporary_skill(DisabledSkill)
        SkillDefinition.objects.create(
            code_name=DisabledSkill.name,
            title=DisabledSkill.title,
            is_enabled=False,
        )
        item = WorkItem.objects.create(title="Disabled skill", current_agent=self.agent)

        result = self.engine.execute_skill(item, self.agent, DisabledSkill.name, {})

        item.refresh_from_db()
        self.assertFalse(result.success)
        self.assertEqual(item.state, WorkItem.State.FAILED)

    def test_approval_required_skill_waits_for_manager(self):
        SkillDefinition.objects.create(
            code_name="instagram_content_writer",
            title="Instagram content",
            category="social",
            requires_approval=True,
            is_enabled=True,
        )
        item = WorkItem.objects.create(
            title="Prepare a draft",
            current_agent=self.agent,
            payload={"topic": "market recap"},
        )

        result = self.engine.execute_skill(
            item,
            self.agent,
            "instagram_content_writer",
            {"topic": "market recap"},
        )

        item.refresh_from_db()
        self.agent.refresh_from_db()
        self.assertTrue(result.success)
        self.assertEqual(item.state, WorkItem.State.WAITING_APPROVAL)
        self.assertEqual(self.agent.status, Agent.Status.WAITING_APPROVAL)
        self.assertTrue(
            ApprovalRequest.objects.filter(
                work_item=item,
                decision=ApprovalRequest.Decision.PENDING,
            ).exists()
        )

    def test_manager_gate_does_not_dispatch_external_notification(self):
        item = WorkItem.objects.create(title="Manager gate", current_agent=self.agent)
        approval = ApprovalRequest.objects.create(
            work_item=item,
            requested_by=self.agent,
            action_name="manager_gate",
            summary="Approve continuation",
            preview_data={
                "skill_code": "telegram_channel_publisher",
                "payload": {"message": "must not be sent from manager gate"},
            },
        )

        with patch.object(self.engine, "_send_telegram_message") as sender:
            dispatched = self.engine._dispatch_approved_action(approval)

        self.assertFalse(dispatched)
        sender.assert_not_called()

    def test_pending_approval_keeps_agent_waiting(self):
        item = WorkItem.objects.create(
            title="Pending approval",
            current_agent=self.agent,
            state=WorkItem.State.WAITING_APPROVAL,
        )
        ApprovalRequest.objects.create(
            work_item=item,
            requested_by=self.agent,
            action_name="instagram_content_writer",
            summary="Review draft",
        )
        self.agent.status = Agent.Status.WAITING_APPROVAL
        self.agent.save(update_fields=["status", "updated_at"])

        _reconcile_stuck_agent_status(self.agent)
        self.agent.refresh_from_db()

        self.assertEqual(self.agent.status, Agent.Status.WAITING_APPROVAL)
