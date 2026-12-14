import json
import threading
from typing import Any, Dict, Optional

from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods, require_POST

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


def _active_work_states():
    states = []
    for attr in ("PENDING", "QUEUED", "OPEN", "NEW", "WAITING_APPROVAL"):
        val = getattr(WorkItem.State, attr, None)
        if val is not None and val not in states:
            states.append(val)
    if not states:
        excluded = {
            getattr(WorkItem.State, "COMPLETED", "completed"),
            getattr(WorkItem.State, "FAILED", "failed"),
            getattr(WorkItem.State, "CANCELLED", "cancelled"),
        }
        states = [choice[0] for choice in WorkItem.State.choices if choice[0] not in excluded]
    return states


def _serialize_agent(agent: Agent) -> Dict[str, Any]:
    single_skill = list(agent.skills.values_list("code_name", flat=True)[:1])
    active_states = _active_work_states()
    active_queue_count = WorkItem.objects.filter(
        current_agent=agent,
        state__in=active_states,
    ).count()
    return {
        "id": agent.id,
        "name": agent.name,
        "role_title": agent.role_title,
        "desk_id": agent.desk_id,
        "desk_name": agent.desk.name if agent.desk else None,
        "status": agent.status,
        "status_label": agent.get_status_display(),
        "current_activity": agent.current_activity,
        "watch_skill_code": agent.watch_skill_code,
        "watch_focus": agent.watch_focus,
        "watch_interval_seconds": agent.watch_interval_seconds,
        "queued_work_count": active_queue_count,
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
        "created_at": item.created_at.isoformat() if item.created_at else None,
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


def _extract_handoff_target_id(data: Dict[str, Any]) -> Optional[int]:
    for key in ("handoff_to_agent_id", "auto_handoff_to_agent_id", "to_agent_id"):
        raw = data.get(key)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            val = int(raw)
            if val > 0:
                return val
        except (TypeError, ValueError):
            continue
    return None


def _release_agent_if_not_waiting(agent: Agent, activity_text: str) -> None:
    if agent.status != Agent.Status.WAITING_APPROVAL:
        agent.status = Agent.Status.IDLE
        agent.current_activity = activity_text
        agent.save(update_fields=["status", "current_activity", "updated_at"])


def _maybe_auto_handoff(
    work_item: WorkItem,
    from_agent: Agent,
    payload: Dict[str, Any],
) -> Optional[Agent]:
    if not isinstance(payload, dict):
        return None
    target_id = _extract_handoff_target_id(payload)
    if not target_id or target_id == from_agent.id:
        return None

    target_agent = Agent.objects.filter(id=target_id).exclude(id=from_agent.id).first()
    if not target_agent:
        return None

    office_engine.handoff_work(
        work_item=work_item,
        from_agent=from_agent,
        to_agent=target_agent,
        note=f"ارجاع خودکار از طریق هسته ایجنت توسط {from_agent.name} به {target_agent.name}.",
    )
    return target_agent


def _run_single_work_item_for_agent(work_item: WorkItem, agent: Agent, skill_code: str) -> bool:
    payload = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
    res = office_engine.execute_skill(
        work_item=work_item,
        agent=agent,
        skill_code_name=skill_code,
        params=payload,
    )

    handed_off_to: Optional[Agent] = None
    with transaction.atomic():
        work_item.refresh_from_db()
        agent.refresh_from_db()

        success = bool(getattr(res, "success", False))
        if success:
            if work_item.state != WorkItem.State.COMPLETED:
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="COMPLETED",
                    message=f"پرونده '{work_item.title}' توسط {agent.name} تکمیل شد.",
                    meta={"agent_id": agent.id, "skill": skill_code},
                )
            handed_off_to = _maybe_auto_handoff(work_item=work_item, from_agent=agent, payload=payload)
            activity = (
                f"ارجاع شد به {handed_off_to.name}"
                if handed_off_to
                else "پرونده انجام شد — آماده کار بعدی"
            )
            _release_agent_if_not_waiting(agent, activity)
        else:
            if work_item.state == WorkItem.State.IN_PROGRESS:
                work_item.state = WorkItem.State.FAILED
                work_item.save(update_fields=["state", "updated_at"])
            _release_agent_if_not_waiting(agent, "خطا در اجرای پرونده")

    return success


@require_http_methods(["GET"])
def office_state(request):
    desks = [_serialize_desk(d) for d in Desk.objects.select_related("agent").filter(is_active=True).order_by("id")]
    agents = [_serialize_agent(a) for a in Agent.objects.prefetch_related("skills").select_related("desk").order_by("id")]
    skills = list(
        SkillDefinition.objects.filter(is_enabled=True).values(
            "id", "code_name", "title", "category", "description", "requires_approval"
        )
    )
    work_items = [
        _serialize_work_item(w)
        for w in WorkItem.objects.select_related("current_agent").order_by("-id")[:50]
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
        desks = [_serialize_desk(d) for d in Desk.objects.select_related("agent").order_by("id")]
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
            if desk_type == Desk.DeskType.MANAGER:
                existing_mgr = Desk.objects.filter(desk_type=Desk.DeskType.MANAGER, is_active=True).first()
                if existing_mgr:
                    return JsonResponse({"ok": True, "desk": _serialize_desk(existing_mgr)}, status=200)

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
        agents = [_serialize_agent(a) for a in Agent.objects.prefetch_related("skills").select_related("desk").order_by("id")]
        return JsonResponse({"ok": True, "agents": agents})

    data = _parse_json_body(request)
    name = (data.get("name") or "").strip()
    role_title = (data.get("role_title") or "").strip()
    if not name or not role_title:
        return JsonResponse(
            {"ok": False, "error": "فیلدهای 'name' و 'role_title' الزامی هستند."},
            status=400,
        )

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
    handoff_target_id = _extract_handoff_target_id(data) or _extract_handoff_target_id(payload)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            agent = None
            assigned_skill_code = ""

            if agent_id is not None:
                agent = get_object_or_404(Agent, id=agent_id)
                if agent.status in {
                    Agent.Status.WORKING,
                    Agent.Status.WAITING_APPROVAL,
                    Agent.Status.HANDOFF,
                }:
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

            merged_payload = dict(payload)
            for k, v in params.items():
                if k not in merged_payload or merged_payload[k] in ("", None):
                    merged_payload[k] = v
            if handoff_target_id:
                merged_payload["handoff_to_agent_id"] = handoff_target_id

            work_item = WorkItem.objects.create(
                title=title,
                current_agent=agent,
                payload=merged_payload,
            )
            work_item.append_log(
                event="CREATED",
                message=f"تسک '{title}' ایجاد شد.",
                meta={"agent_id": agent.id if agent else None, "skill": assigned_skill_code or None},
            )

        skill_result = None
        handed_off_to: Optional[Agent] = None

        if agent and assigned_skill_code:
            run_params = dict(merged_payload)
            run_params.update(params)
            skill_result = office_engine.execute_skill(
                work_item=work_item,
                agent=agent,
                skill_code_name=assigned_skill_code,
                params=run_params,
            )

            with transaction.atomic():
                work_item.refresh_from_db()
                agent.refresh_from_db()

                if getattr(skill_result, "success", False):
                    if work_item.state == WorkItem.State.IN_PROGRESS:
                        work_item.state = WorkItem.State.COMPLETED
                        work_item.save(update_fields=["state", "updated_at"])
                        work_item.append_log(
                            event="COMPLETED",
                            message=f"تسک '{work_item.title}' با موفقیت تکمیل شد.",
                            meta={"agent_id": agent.id, "skill": assigned_skill_code},
                        )

                    if work_item.state == WorkItem.State.COMPLETED:
                        handed_off_to = _maybe_auto_handoff(
                            work_item=work_item,
                            from_agent=agent,
                            payload=merged_payload,
                        )

                    activity = (
                        f"ارجاع شد به {handed_off_to.name}"
                        if handed_off_to
                        else "تکمیل شد — آماده کار بعدی"
                    )
                    _release_agent_if_not_waiting(agent, activity)
                else:
                    if work_item.state == WorkItem.State.IN_PROGRESS:
                        work_item.state = WorkItem.State.FAILED
                        work_item.save(update_fields=["state", "updated_at"])
                    _release_agent_if_not_waiting(agent, "خطا در اجرای کار")

        work_item.refresh_from_db()

    response_payload: Dict[str, Any] = {
        "ok": True,
        "work_item": _serialize_work_item(work_item),
        "handed_off_to_agent_id": handed_off_to.id if handed_off_to else None,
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
@require_http_methods(["DELETE", "POST"])
def delete_work_item(request, work_item_id: int):
    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            work_item = get_object_or_404(WorkItem, id=work_item_id)
            deleted_id = work_item.id
            ApprovalRequest.objects.filter(work_item=work_item).delete()
            work_item.delete()

    return JsonResponse({"ok": True, "deleted_id": deleted_id})


@csrf_exempt
@require_http_methods(["POST"])
def handoff_work_item(request):
    data = _parse_json_body(request)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            to_agent = get_object_or_404(Agent, id=data.get("to_agent_id"))
            from_agent_raw = data.get("from_agent_id")
            if from_agent_raw is not None and str(from_agent_raw).strip() != "":
                from_agent = get_object_or_404(Agent, id=from_agent_raw)
            else:
                from_agent = (
                    Agent.objects.exclude(id=to_agent.id).order_by("id").first() or to_agent
                )

            note = (data.get("note") or "").strip()
            title = (data.get("title") or note or f"ارجاع به {to_agent.name}").strip()

            raw_wid = data.get("work_item_id")
            if raw_wid is not None and str(raw_wid).strip() != "":
                work_item = get_object_or_404(WorkItem, id=raw_wid)
            else:
                work_item = WorkItem.objects.create(
                    title=title,
                    current_agent=from_agent,
                    payload={"note": note, "handoff_to_agent_id": to_agent.id},
                )

            office_engine.handoff_work(
                work_item=work_item,
                from_agent=from_agent,
                to_agent=to_agent,
                note=note,
            )
            work_item.refresh_from_db()
            from_agent.refresh_from_db()
            to_agent.refresh_from_db()
            if from_agent.id != to_agent.id:
                _release_agent_if_not_waiting(from_agent, f"ارجاع شد به {to_agent.name}")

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
    work_item_id = data.get("work_item_id")
    focus = (data.get("focus") or "").strip()
    handoff_target_id = _extract_handoff_target_id(data)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            agent = get_object_or_404(Agent, id=agent_id)
            assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])

            if interval <= 0:
                agent.watch_skill_code = ""
                agent.watch_focus = ""
                agent.watch_interval_seconds = 0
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

            selected_work = None
            if work_item_id is not None and str(work_item_id).strip() != "":
                selected_work = WorkItem.objects.filter(id=work_item_id).first()
                if not selected_work:
                    return JsonResponse(
                        {"ok": False, "error": "تسک انتخاب‌شده یافت نشد."},
                        status=404,
                    )
                if selected_work.current_agent_id != agent.id:
                    selected_work.current_agent = agent
                    selected_work.save(update_fields=["current_agent", "updated_at"])
            else:
                selected_work = (
                    WorkItem.objects.filter(current_agent=agent)
                    .exclude(title__startswith="[پایش #")
                    .order_by("-id")
                    .first()
                ) or WorkItem.objects.order_by("-id").first()

                if not selected_work:
                    return JsonResponse(
                        {
                            "ok": False,
                            "error": "ابتدا یک تسک بسازید تا برای پایش دوره‌ای انتخاب شود.",
                        },
                        status=400,
                    )

            payload_dict = dict(selected_work.payload) if isinstance(selected_work.payload, dict) else {}
            if "handoff_to_agent_id" in data:
                if handoff_target_id:
                    payload_dict["handoff_to_agent_id"] = handoff_target_id
                else:
                    payload_dict.pop("handoff_to_agent_id", None)
                selected_work.payload = payload_dict
                selected_work.save(update_fields=["payload", "updated_at"])

            derived_focus = (
                focus
                or payload_dict.get("topic")
                or payload_dict.get("symbol")
                or payload_dict.get("pair")
                or selected_work.title
            )
            now_ts = int(timezone.now().timestamp())
            watch_label = f"WI#{selected_work.id}@{now_ts}:{derived_focus}"

            handoff_note = ""
            if payload_dict.get("handoff_to_agent_id"):
                dst_ag = Agent.objects.filter(id=payload_dict["handoff_to_agent_id"]).first()
                if dst_ag:
                    handoff_note = f" + ارجاع به {dst_ag.name}"

            agent.watch_skill_code = assigned_skill
            agent.watch_focus = watch_label[:120]
            agent.watch_interval_seconds = interval
            agent.current_activity = f"پایش فعال ({selected_work.title}) هر {interval}s{handoff_note}"
            agent.save(
                update_fields=[
                    "watch_skill_code",
                    "watch_focus",
                    "watch_interval_seconds",
                    "current_activity",
                    "updated_at",
                ]
            )

            selected_work.append_log(
                event="WATCH_STARTED",
                message=f"پایش دوره‌ای روی تسک #{selected_work.id} ('{selected_work.title}') هر {interval} ثانیه استارت شد{handoff_note}.",
                meta={
                    "agent_id": agent.id,
                    "work_item_id": selected_work.id,
                    "interval_seconds": interval,
                    "handoff_to_agent_id": payload_dict.get("handoff_to_agent_id"),
                },
            )

    return JsonResponse(
        {
            "ok": True,
            "agent": _serialize_agent(agent),
            "selected_work_item_id": selected_work.id,
        }
    )


def _parse_watch_meta(agent: Agent):
    raw = (agent.watch_focus or "").strip()
    work_item_id = None
    started_ts = None
    focus_val = raw

    if raw.startswith("WI#"):
        body = raw[3:]
        parts = body.split(":", 1)
        head = parts[0]
        focus_val = parts[1].strip() if len(parts) > 1 else ""
        if "@" in head:
            wid_str, ts_str = head.split("@", 1)
            if wid_str.strip().isdigit():
                work_item_id = int(wid_str.strip())
            if ts_str.strip().isdigit():
                started_ts = int(ts_str.strip())
        elif head.strip().isdigit():
            work_item_id = int(head.strip())

    base_work = None
    if work_item_id:
        base_work = WorkItem.objects.filter(id=work_item_id).first()
    if not base_work:
        base_work = WorkItem.objects.filter(current_agent=agent).order_by("-id").first()

    return base_work, started_ts, focus_val


@csrf_exempt
@require_http_methods(["POST"])
def office_tick(request):
    if not _OFFICE_DB_LOCK.acquire(blocking=False):
        return JsonResponse({"ok": True, "triggered": [], "skipped": "busy"})

    triggered = []
    try:
        now = timezone.now()
        now_ts = int(now.timestamp())
        due_tasks = []

        agents = list(
            Agent.objects.prefetch_related("skills")
            .filter(watch_interval_seconds__gt=0)
            .exclude(watch_skill_code="")
        )

        for agent in agents:
            if agent.status in {
                Agent.Status.WORKING,
                Agent.Status.WAITING_APPROVAL,
                Agent.Status.HANDOFF,
            }:
                continue

            assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])
            if not assigned_skills:
                continue

            only_skill = assigned_skills[0]
            base_work, started_ts, focus_val = _parse_watch_meta(agent)
            if not base_work:
                continue

            last_run_item = (
                WorkItem.objects.filter(
                    current_agent=agent,
                    title__startswith=f"[پایش #{base_work.id}]",
                )
                .order_by("-created_at")
                .first()
            )
            if last_run_item:
                reference_time = last_run_item.created_at
            elif started_ts:
                reference_time = timezone.datetime.fromtimestamp(started_ts, tz=now.tzinfo)
            else:
                reference_time = base_work.updated_at

            elapsed = (now - reference_time).total_seconds()
            if elapsed >= agent.watch_interval_seconds:
                due_tasks.append((agent.id, only_skill, base_work.id, focus_val))

        for agent_id, skill_code, base_work_id, focus_val in due_tasks:
            with transaction.atomic():
                agent = Agent.objects.get(id=agent_id)
                base_work = WorkItem.objects.filter(id=base_work_id).first()
                if not base_work:
                    continue

                base_payload = dict(base_work.payload) if isinstance(base_work.payload, dict) else {}
                resolved_focus = (
                    focus_val
                    or base_payload.get("topic")
                    or base_payload.get("symbol")
                    or base_payload.get("pair")
                    or base_work.title
                )
                payload = {
                    **base_payload,
                    "topic": resolved_focus,
                    "symbol": resolved_focus,
                    "pair": resolved_focus,
                    "source_work_item_id": base_work.id,
                    "watch_run": True,
                }
                title = f"[پایش #{base_work.id}] {base_work.title}"

                run_item = WorkItem.objects.create(
                    title=title,
                    current_agent=agent,
                    payload=payload,
                )
                run_item.append_log(
                    event="AUTO_WATCH_START",
                    message=f"اجرای دوره‌ای تسک #{base_work.id} ('{base_work.title}') توسط {agent.name}.",
                    meta={"agent_id": agent.id, "skill": skill_code, "source_work_item_id": base_work.id},
                )

                agent.watch_focus = f"WI#{base_work.id}@{now_ts}:{resolved_focus}"[:120]
                agent.save(update_fields=["watch_focus", "updated_at"])

            res = office_engine.execute_skill(
                work_item=run_item,
                agent=agent,
                skill_code_name=skill_code,
                params=payload,
            )

            handed_off_to: Optional[Agent] = None
            success = bool(getattr(res, "success", False))
            with transaction.atomic():
                run_item.refresh_from_db()
                agent.refresh_from_db()
                if success and run_item.state == WorkItem.State.IN_PROGRESS:
                    run_item.state = WorkItem.State.COMPLETED
                    run_item.save(update_fields=["state", "updated_at"])
                    run_item.append_log(
                        event="COMPLETED",
                        message=f"اجرای دوره‌ای تسک #{base_work_id} تکمیل شد.",
                        meta={"agent_id": agent.id, "skill": skill_code, "source_work_item_id": base_work_id},
                    )
                elif not success and run_item.state == WorkItem.State.IN_PROGRESS:
                    run_item.state = WorkItem.State.FAILED
                    run_item.save(update_fields=["state", "updated_at"])

                if success and run_item.state == WorkItem.State.COMPLETED:
                    handed_off_to = _maybe_auto_handoff(
                        work_item=run_item,
                        from_agent=agent,
                        payload=payload,
                    )

                activity = (
                    f"خطا در پایش (#{base_work_id})"
                    if not success
                    else f"پایش فعال (#{base_work_id}) هر {agent.watch_interval_seconds}s"
                )
                _release_agent_if_not_waiting(agent, activity)

            triggered.append(
                {
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "work_item_id": run_item.id,
                    "source_work_item_id": base_work_id,
                    "handed_off_to_agent_id": handed_off_to.id if handed_off_to else None,
                    "success": res.success,
                    "summary": res.summary,
                }
            )
    finally:
        _OFFICE_DB_LOCK.release()

    return JsonResponse({"ok": True, "triggered": triggered})


@csrf_exempt
@require_POST
def agent_process_queue(request, agent_id: int):
    if not _OFFICE_DB_LOCK.acquire(blocking=False):
        return JsonResponse({"ok": True, "processed": 0, "skipped": "busy"})

    processed = 0
    try:
        agent = Agent.objects.prefetch_related("skills").filter(id=agent_id).first()
        if not agent:
            return JsonResponse({"ok": False, "error": "کارمند یافت نشد."}, status=404)

        if agent.status in {Agent.Status.WORKING, Agent.Status.WAITING_APPROVAL, Agent.Status.HANDOFF}:
            return JsonResponse({"ok": True, "processed": 0, "skipped": "agent_busy"})

        assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])
        skill_code = assigned_skills[0] if assigned_skills else (agent.watch_skill_code or "")
        if not skill_code:
            return JsonResponse(
                {"ok": False, "error": "مهارتی برای این کارمند ثبت نشده است."},
                status=400,
            )

        closed_states = {
            getattr(WorkItem.State, "COMPLETED", "completed"),
            getattr(WorkItem.State, "FAILED", "failed"),
            getattr(WorkItem.State, "CANCELLED", "cancelled"),
        }
        waiting_approval_state = getattr(WorkItem.State, "WAITING_APPROVAL", "waiting_approval")

        pending_items = list(
            WorkItem.objects.filter(current_agent=agent)
            .exclude(state__in=closed_states | {waiting_approval_state})
            .order_by("id")[:3]
        )

        for item in pending_items:
            if _run_single_work_item_for_agent(item, agent, skill_code):
                processed += 1
    finally:
        _OFFICE_DB_LOCK.release()

    return JsonResponse({"ok": True, "processed": processed, "agent_id": agent_id})