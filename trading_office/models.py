from django.db import models
from django.utils import timezone


class Desk(models.Model):
    """میز کار در اتاق مجازی (شامل میز مدیریت یا میز ایجنت‌ها)."""

    class DeskType(models.TextChoices):
        MANAGER = "manager", "میز مدیریت"
        EMPLOYEE = "employee", "میز کارمند"

    name = models.CharField(max_length=120)
    desk_type = models.CharField(
        max_length=20, choices=DeskType.choices, default=DeskType.EMPLOYEE
    )
    pos_x = models.FloatField(default=0.0)
    pos_y = models.FloatField(default=0.0)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["id"]

    def __str__(self) -> str:
        return f"{self.name} ({self.get_desk_type_display()})"


class SkillDefinition(models.Model):
    """تعریف مهارت در دیتابیس برای اتصال به کدهای ثبت‌شده در SkillRegistry."""

    code_name = models.CharField(max_length=100, unique=True)
    title = models.CharField(max_length=150)
    category = models.CharField(max_length=50, default="general")
    description = models.TextField(blank=True)
    requires_approval = models.BooleanField(default=False)
    is_enabled = models.BooleanField(default=True)

    def __str__(self) -> str:
        return f"{self.title} [{self.code_name}]"


class Agent(models.Model):
    """ایجنت هوش مصنوعی که روی یک میز مستقر می‌شود."""

    class Status(models.TextChoices):
        IDLE = "idle", "بیکار / آماده"
        WORKING = "working", "در حال انجام کار"
        HANDOFF = "handoff", "در حال ارجاع"
        WAITING_APPROVAL = "waiting_approval", "منتظر تایید مدیر"
        OFFLINE = "offline", "غیرفعال"

    name = models.CharField(max_length=120)
    role_title = models.CharField(max_length=150)
    desk = models.OneToOneField(
        Desk, on_delete=models.SET_NULL, null=True, blank=True, related_name="agent"
    )
    skills = models.ManyToManyField(SkillDefinition, blank=True, related_name="agents")
    system_prompt = models.TextField(blank=True)
    watch_skill_code = models.CharField(max_length=100, blank=True, default="")
    watch_focus = models.CharField(max_length=120, blank=True, default="")
    watch_interval_seconds = models.PositiveIntegerField(default=0)  # 0 = غیرفعال
    status = models.CharField(max_length=30, choices=Status.choices, default=Status.IDLE)
    current_activity = models.CharField(max_length=255, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"{self.name} - {self.role_title}"


class WorkItem(models.Model):
    """یک کار یا پرونده که بین ایجنت‌ها می‌چرخد یا به مدیر ارجاع می‌شود."""

    class State(models.TextChoices):
        CREATED = "created", "ایجاد شده"
        IN_PROGRESS = "in_progress", "در حال اجرا"
        WAITING_APPROVAL = "waiting_approval", "ارجاع‌شده به میز مدیریت"
        APPROVED = "approved", "تایید شده توسط مدیر"
        REJECTED = "rejected", "رد شده توسط مدیر"
        COMPLETED = "completed", "تکمیل‌شده"
        FAILED = "failed", "ناموفق"

    title = models.CharField(max_length=200)
    state = models.CharField(max_length=30, choices=State.choices, default=State.CREATED)
    current_agent = models.ForeignKey(
        Agent, on_delete=models.SET_NULL, null=True, blank=True, related_name="work_items"
    )
    payload = models.JSONField(default=dict, blank=True)
    output_log = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def append_log(self, event: str, message: str, meta: dict | None = None) -> None:
        if not isinstance(self.output_log, list):
            self.output_log = []
        self.output_log.append(
            {
                "timestamp": timezone.now().isoformat(),
                "event": event,
                "message": message,
                "meta": meta or {},
            }
        )
        self.save(update_fields=["output_log", "updated_at"])

    def __str__(self) -> str:
        return f"#{self.id} - {self.title} ({self.get_state_display()})"


class ApprovalRequest(models.Model):
    """درخواست روی میز مدیریت برای تایید یا رد توسط شما."""

    class Decision(models.TextChoices):
        PENDING = "pending", "در انتظار تصمیم"
        APPROVED = "approved", "تایید شد"
        REJECTED = "rejected", "رد شد"

    work_item = models.ForeignKey(
        WorkItem, on_delete=models.CASCADE, related_name="approvals"
    )
    requested_by = models.ForeignKey(
        Agent, on_delete=models.SET_NULL, null=True, blank=True, related_name="approval_requests"
    )
    action_name = models.CharField(max_length=120)
    summary = models.TextField()
    preview_data = models.JSONField(default=dict, blank=True)
    decision = models.CharField(
        max_length=20, choices=Decision.choices, default=Decision.PENDING
    )
    manager_note = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    decided_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"Approval #{self.id} for {self.work_item_id} [{self.decision}]"