import json
import threading
from typing import Any, Dict

from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .engine import office_engine
from .models import Agent, ApprovalRequest, Desk, SkillDefinition, WorkItem

_OFFICE_DB_LOCK = threading.Lock()


def _parse_json_body(request) -> Dict[str, Any]:
    if not request.body:
        return {}
    try:
        return json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _serialize_desk(desk: Desk) -> Dict[str, Any]:
    assigned_agent = getattr(desk, "agent", None)
    return {
        "id": desk.id,
        "name": desk.name,
        "desk_type": desk.desk_type,
        "desk_type_label": desk.get_desk_type_display(),
        "pos_x": desk.pos_x,
        "pos_y": desk.pos_y,
        "is_active": desk.is_active,
        "agent_id": assigned_agent.id if assigned_agent else None,
        "agent_name": assigned_agent.name if assigned_agent else None,
    }


def _serialize_agent(agent: Agent) -> Dict[str, Any]:
    # نمایش حداکثر ۱ مهارت اختصاصی ثبت‌شده برای کارمند
    single_skill = list(agent.skills.values_list("code_name", flat=True)[:1])
    return {
        "id": agent.id,
        "name": agent.name,
        "role_title": agent.role_title,
        "desk_id": agent.desk_id,
        "desk_name": agent.desk.name if agent.desk else None,
        "status": agent.status,
        "status_label": agent.get_status_display(),
        "current_activity": agent.current_activity,
        "skills": single_skill,
        "updated_at": agent.updated_at.isoformat(),
    }


def _serialize_work_item(item: WorkItem) -> Dict[str, Any]:
    return {
        "id": item.id,
        "title": item.title,
        "state": item.state,
        "state_label": item.get_state_display(),
        "current_agent_id": item.current_agent_id,
        "current_agent_name": item.current_agent.name if item.current_agent else None,
        "payload": item.payload,
        "output_log": item.output_log,
        "updated_at": item.updated_at.isoformat(),
    }


def _serialize_approval(approval: ApprovalRequest) -> Dict[str, Any]:
    return {
        "id": approval.id,
        "work_item_id": approval.work_item_id,
        "work_item_title": approval.work_item.title,
        "requested_by_id": approval.requested_by_id,
        "requested_by_name": approval.requested_by.name if approval.requested_by else None,
        "action_name": approval.action_name,
        "summary": approval.summary,
        "preview_data": approval.preview_data,
        "decision": approval.decision,
        "manager_note": approval.manager_note,
        "created_at": approval.created_at.isoformat(),
        "decided_at": approval.decided_at.isoformat() if approval.decided_at else None,
    }


@require_http_methods(["GET"])
def office_state(request):
    desks = [_serialize_desk(d) for d in Desk.objects.select_related("agent").filter(is_active=True)]
    agents = [_serialize_agent(a) for a in Agent.objects.prefetch_related("skills").select_related("desk").all()]
    skills = list(
        SkillDefinition.objects.filter(is_enabled=True).values(
            "id", "code_name", "title", "category", "description", "requires_approval"
        )
    )
    work_items = [
        _serialize_work_item(w)
        for w in WorkItem.objects.select_related("current_agent").order_by("-updated_at")[:30]
    ]
    pending_approvals = [
        _serialize_approval(app)
        for app in ApprovalRequest.objects.select_related("work_item", "requested_by")
        .filter(decision=ApprovalRequest.Decision.PENDING)
        .order_by("-created_at")
    ]

    return JsonResponse(
        {
            "ok": True,
            "desks": desks,
            "agents": agents,
            "skills": skills,
            "work_items": work_items,
            "pending_approvals": pending_approvals,
        }
    )


@csrf_exempt
@require_http_methods(["GET", "POST"])
def desks_collection(request):
    if request.method == "GET":
        desks = [_serialize_desk(d) for d in Desk.objects.select_related("agent").all()]
        return JsonResponse({"ok": True, "desks": desks})

    data = _parse_json_body(request)
    name = (data.get("name") or "").strip()
    if not name:
        return JsonResponse({"ok": False, "error": "فیلد 'name' برای میز الزامی است."}, status=400)

    desk_type = data.get("desk_type", Desk.DeskType.EMPLOYEE)
    valid_types = {choice[0] for choice in Desk.DeskType.choices}
    if desk_type not in valid_types:
        return JsonResponse({"ok": False, "error": "نوع میز نامعتبر است."}, status=400)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            desk = Desk.objects.create(
                name=name,
                desk_type=desk_type,
                pos_x=float(data.get("pos_x", 0.0)),
                pos_y=float(data.get("pos_y", 0.0)),
                is_active=bool(data.get("is_active", True)),
            )
    return JsonResponse({"ok": True, "desk": _serialize_desk(desk)}, status=201)


@csrf_exempt
@require_http_methods(["GET", "POST"])
def agents_collection(request):
    if request.method == "GET":
        agents = [_serialize_agent(a) for a in Agent.objects.prefetch_related("skills").select_related("desk").all()]
        return JsonResponse({"ok": True, "agents": agents})

    data = _parse_json_body(request)
    name = (data.get("name") or "").strip()
    role_title = (data.get("role_title") or "").strip()
    if not name or not role_title:
        return JsonResponse(
            {"ok": False, "error": "فیلدهای 'name' و 'role_title' الزامی هستند."},
            status=400,
        )

    # محدودیت اکید: هر کارمند فقط ۱ مهارت اختصاصی دارد
    raw_skill_codes = data.get("skills") or []
    single_skill_code = str(raw_skill_codes[0]).strip() if raw_skill_codes else ""
    if not single_skill_code:
        return JsonResponse(
            {"ok": False, "error": "هر کارمند باید دقیقاً ۱ مهارت اختصاصی داشته باشد."},
            status=400,
        )

    matched_skill = SkillDefinition.objects.filter(code_name=single_skill_code, is_enabled=True).first()
    if not matched_skill:
        return JsonResponse(
            {"ok": False, "error": "مهارت انتخاب‌شده معتبر یا فعال نیست."},
            status=400,
        )

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            desk = None
            desk_id = data.get("desk_id")
            if desk_id is not None:
                desk = get_object_or_404(Desk, id=desk_id)

            # اگر روی این میز قبلاً کارمندی نشسته باشد، جایگزین شود تا تداخل OneToOne پیش نیاید
            existing_agent = Agent.objects.filter(desk=desk).first() if desk else None
            if existing_agent:
                existing_agent.name = name
                existing_agent.role_title = role_title
                existing_agent.system_prompt = data.get("system_prompt", "")
                existing_agent.status = data.get("status", Agent.Status.IDLE)
                existing_agent.current_activity = data.get("current_activity", "آماده به کار")
                existing_agent.watch_skill_code = ""
                existing_agent.watch_focus = ""
                existing_agent.watch_interval_seconds = 0
                existing_agent.save()
                agent = existing_agent
            else:
                agent = Agent.objects.create(
                    name=name,
                    role_title=role_title,
                    desk=desk,
                    system_prompt=data.get("system_prompt", ""),
                    status=data.get("status", Agent.Status.IDLE),
                    current_activity=data.get("current_activity", "آماده به کار"),
                )

            agent.skills.set([matched_skill])

    return JsonResponse({"ok": True, "agent": _serialize_agent(agent)}, status=201)


@csrf_exempt
@require_http_methods(["POST"])
def create_and_run_work_item(request):
    data = _parse_json_body(request)
    title = (data.get("title") or "").strip()
    if not title:
        return JsonResponse({"ok": False, "error": "فیلد 'title' الزامی است."}, status=400)

    agent_id = data.get("agent_id")
    requested_skill_code = (data.get("skill_code") or "").strip()
    params = data.get("params") if isinstance(data.get("params"), dict) else {}
    payload = data.get("payload") if isinstance(data.get("payload"), dict) else {}

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            agent = None
            assigned_skill_code = ""

            if agent_id is not None:
                agent = get_object_or_404(Agent, id=agent_id)
                if agent.status in {Agent.Status.WORKING, Agent.Status.WAITING_APPROVAL}:
                    return JsonResponse(
                        {"ok": False, "error": "این کارمند هم‌اکنون مشغول انجام کار است."},
                        status=409,
                    )

                assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])
                if not assigned_skills:
                    return JsonResponse(
                        {"ok": False, "error": "هیچ مهارت اختصاصی برای این کارمند ثبت نشده است."},
                        status=400,
                    )

                assigned_skill_code = assigned_skills[0]
                if requested_skill_code and requested_skill_code != assigned_skill_code:
                    return JsonResponse(
                        {"ok": False, "error": "هر کارمند فقط مجاز به انجام ۱ کار اختصاصی خود است."},
                        status=400,
                    )
            elif requested_skill_code:
                return JsonResponse(
                    {"ok": False, "error": "برای اجرای مهارت، 'agent_id' الزامی است."},
                    status=400,
                )

            work_item = WorkItem.objects.create(
                title=title,
                current_agent=agent,
                payload=payload,
            )
            work_item.append_log(event="CREATED", message=f"کار '{title}' ایجاد شد.")

        skill_result = None
        if agent and assigned_skill_code:
            skill_result = office_engine.execute_skill(
                work_item=work_item,
                agent=agent,
                skill_code_name=assigned_skill_code,
                params=params or payload,
            )

        work_item.refresh_from_db()

    response_payload: Dict[str, Any] = {
        "ok": True,
        "work_item": _serialize_work_item(work_item),
    }
    if skill_result is not None:
        response_payload["skill_result"] = {
            "success": skill_result.success,
            "summary": skill_result.summary,
            "data": skill_result.data,
            "error": skill_result.error,
        }

    return JsonResponse(response_payload, status=201)


@csrf_exempt
@require_http_methods(["POST"])
def handoff_work_item(request):
    data = _parse_json_body(request)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            work_item = get_object_or_404(WorkItem, id=data.get("work_item_id"))
            from_agent = get_object_or_404(Agent, id=data.get("from_agent_id"))
            to_agent = get_object_or_404(Agent, id=data.get("to_agent_id"))
            note = (data.get("note") or "").strip()

            office_engine.handoff_work(
                work_item=work_item,
                from_agent=from_agent,
                to_agent=to_agent,
                note=note,
            )
            work_item.refresh_from_db()

    return JsonResponse(
        {
            "ok": True,
            "work_item": _serialize_work_item(work_item),
            "from_agent": _serialize_agent(from_agent),
            "to_agent": _serialize_agent(to_agent),
        }
    )


@csrf_exempt
@require_http_methods(["POST"])
def resolve_approval(request, approval_id: int):
    data = _parse_json_body(request)
    if "approved" not in data:
        return JsonResponse(
            {"ok": False, "error": "فیلد بولین 'approved' الزامی است."},
            status=400,
        )

    approved = bool(data["approved"])
    manager_note = (data.get("manager_note") or "").strip()

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            approval = get_object_or_404(ApprovalRequest, id=approval_id)
            if approval.decision != ApprovalRequest.Decision.PENDING:
                return JsonResponse(
                    {"ok": False, "error": "این درخواست قبلاً تعیین تکلیف شده است."},
                    status=400,
                )

            work_item = office_engine.resolve_approval(
                approval=approval,
                approved=approved,
                manager_note=manager_note,
            )
            approval.refresh_from_db()

    return JsonResponse(
        {
            "ok": True,
            "approval": _serialize_approval(approval),
            "work_item": _serialize_work_item(work_item),
        }
    )


@csrf_exempt
@require_http_methods(["POST"])
def configure_agent_watch(request, agent_id: int):
    data = _parse_json_body(request)
    interval = int(data.get("interval_seconds", 0) or 0)
    requested_skill_code = (data.get("skill_code") or "").strip()
    focus = (data.get("focus") or "").strip()

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            agent = get_object_or_404(Agent, id=agent_id)
            assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])

            if interval > 0:
                if not assigned_skills:
                    return JsonResponse(
                        {"ok": False, "error": "هیچ مهارت اختصاصی برای این کارمند ثبت نشده است."},
                        status=400,
                    )
                assigned_skill = assigned_skills[0]
                if requested_skill_code and requested_skill_code != assigned_skill:
                    return JsonResponse(
                        {"ok": False, "error": "پایش دوره‌ای فقط برای ۱ مهارت اختصاصی کارمند مجاز است."},
                        status=400,
                    )
            else:
                assigned_skill = ""

            agent.watch_skill_code = assigned_skill if interval > 0 else ""
            agent.watch_focus = focus if interval > 0 else ""
            agent.watch_interval_seconds = max(0, interval)
            if agent.watch_interval_seconds > 0:
                agent.current_activity = f"پایش خودکار ({focus or assigned_skill}) هر {interval}s"
            else:
                agent.current_activity = "پایش خودکار متوقف شد"

            agent.save(
                update_fields=[
                    "watch_skill_code",
                    "watch_focus",
                    "watch_interval_seconds",
                    "current_activity",
                    "updated_at",
                ]
            )

    return JsonResponse({"ok": True, "agent": _serialize_agent(agent)})


@csrf_exempt
@require_http_methods(["POST"])
def office_tick(request):
    # جلوگیری از همزمانی دو درخواست tick و قفل شدن دیتابیس
    if not _OFFICE_DB_LOCK.acquire(blocking=False):
        return JsonResponse({"ok": True, "triggered": [], "skipped": "busy"})

    triggered = []
    try:
        now = timezone.now()
        due_tasks = []

        with transaction.atomic():
            agents = (
                Agent.objects.prefetch_related("skills")
                .filter(watch_interval_seconds__gt=0)
                .exclude(watch_skill_code="")
            )
            for agent in agents:
                if agent.status in {Agent.Status.WORKING, Agent.Status.WAITING_APPROVAL}:
                    continue

                assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])
                if not assigned_skills:
                    continue

                only_skill = assigned_skills[0]
                elapsed = (now - agent.updated_at).total_seconds()
                if elapsed >= agent.watch_interval_seconds:
                    # ثبت زمان و قفل روی تک‌مهارت قبل از اجرا برای جلوگیری از اجرای تکراری
                    agent.updated_at = now
                    agent.watch_skill_code = only_skill
                    agent.save(update_fields=["updated_at", "watch_skill_code"])
                    due_tasks.append((agent.id, only_skill, agent.watch_focus))

        # اجرای نوبتی (یک‌به‌یک) هر تسک در تراکنش مستقل
        for agent_id, skill_code, focus in due_tasks:
            with transaction.atomic():
                agent = Agent.objects.get(id=agent_id)
                title = f"پایش خودکار {focus or skill_code}"
                payload = {
                    "topic": focus,
                    "symbol": focus,
                    "pair": focus,
                }
                work_item = WorkItem.objects.create(
                    title=title,
                    current_agent=agent,
                    payload=payload,
                )
                work_item.append_log(
                    event="AUTO_WATCH_START",
                    message=f"اجرای دوره‌ای برای '{focus or 'عمومی'}' توسط {agent.name}.",
                )

            res = office_engine.execute_skill(
                work_item=work_item,
                agent=agent,
                skill_code_name=skill_code,
                params=payload,
            )
            triggered.append(
                {
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "work_item_id": work_item.id,
                    "success": res.success,
                    "summary": res.summary,
                }
            )
    finally:
        _OFFICE_DB_LOCK.release()

    return JsonResponse({"ok": True, "triggered": triggered})