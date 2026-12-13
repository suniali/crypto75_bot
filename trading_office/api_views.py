import json
from typing import Any, Dict

from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .engine import office_engine
from .models import Agent, ApprovalRequest, Desk, SkillDefinition, WorkItem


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
    return {
        "id": agent.id,
        "name": agent.name,
        "role_title": agent.role_title,
        "desk_id": agent.desk_id,
        "desk_name": agent.desk.name if agent.desk else None,
        "status": agent.status,
        "status_label": agent.get_status_display(),
        "current_activity": agent.current_activity,
        "skills": list(agent.skills.values_list("code_name", flat=True)),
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
    desks = [_serialize_desk(d) for d in Desk.objects.filter(is_active=True)]
    agents = [_serialize_agent(a) for a in Agent.objects.prefetch_related("skills", "desk").all()]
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
        desks = [_serialize_desk(d) for d in Desk.objects.all()]
        return JsonResponse({"ok": True, "desks": desks})

    data = _parse_json_body(request)
    name = (data.get("name") or "").strip()
    if not name:
        return JsonResponse({"ok": False, "error": "فیلد 'name' برای میز الزامی است."}, status=400)

    desk_type = data.get("desk_type", Desk.DeskType.EMPLOYEE)
    valid_types = {choice[0] for choice in Desk.DeskType.choices}
    if desk_type not in valid_types:
        return JsonResponse({"ok": False, "error": "نوع میز نامعتبر است."}, status=400)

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
        agents = [_serialize_agent(a) for a in Agent.objects.prefetch_related("skills", "desk").all()]
        return JsonResponse({"ok": True, "agents": agents})

    data = _parse_json_body(request)
    name = (data.get("name") or "").strip()
    role_title = (data.get("role_title") or "").strip()
    if not name or not role_title:
        return JsonResponse(
            {"ok": False, "error": "فیلدهای 'name' و 'role_title' الزامی هستند."},
            status=400,
        )

    desk = None
    desk_id = data.get("desk_id")
    if desk_id is not None:
        desk = get_object_or_404(Desk, id=desk_id)

    agent = Agent.objects.create(
        name=name,
        role_title=role_title,
        desk=desk,
        system_prompt=data.get("system_prompt", ""),
        status=data.get("status", Agent.Status.IDLE),
        current_activity=data.get("current_activity", "آماده به کار"),
    )

    skill_codes = data.get("skills") or []
    if skill_codes:
        matched_skills = SkillDefinition.objects.filter(code_name__in=skill_codes, is_enabled=True)
        agent.skills.set(matched_skills)

    return JsonResponse({"ok": True, "agent": _serialize_agent(agent)}, status=201)


@csrf_exempt
@require_http_methods(["POST"])
def create_and_run_work_item(request):
    data = _parse_json_body(request)
    title = (data.get("title") or "").strip()
    if not title:
        return JsonResponse({"ok": False, "error": "فیلد 'title' الزامی است."}, status=400)

    agent = None
    agent_id = data.get("agent_id")
    if agent_id is not None:
        agent = get_object_or_404(Agent, id=agent_id)

    work_item = WorkItem.objects.create(
        title=title,
        current_agent=agent,
        payload=data.get("payload") if isinstance(data.get("payload"), dict) else {},
    )
    work_item.append_log(event="CREATED", message=f"کار '{title}' ایجاد شد.")

    skill_code = (data.get("skill_code") or "").strip()
    params = data.get("params") if isinstance(data.get("params"), dict) else {}

    skill_result = None
    if skill_code:
        if not agent:
            return JsonResponse(
                {"ok": False, "error": "برای اجرای مهارت، 'agent_id' الزامی است."},
                status=400,
            )
        skill_result = office_engine.execute_skill(
            work_item=work_item,
            agent=agent,
            skill_code_name=skill_code,
            params=params,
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
    approval = get_object_or_404(ApprovalRequest, id=approval_id)
    if approval.decision != ApprovalRequest.Decision.PENDING:
        return JsonResponse(
            {"ok": False, "error": "این درخواست قبلاً تعیین تکلیف شده است."},
            status=400,
        )

    data = _parse_json_body(request)
    if "approved" not in data:
        return JsonResponse(
            {"ok": False, "error": "فیلد بولین 'approved' الزامی است."},
            status=400,
        )

    approved = bool(data["approved"])
    manager_note = (data.get("manager_note") or "").strip()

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