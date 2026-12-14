import json
import math
import re
import threading
from functools import wraps
from typing import Any, Dict, List, Optional

from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.views.decorators.http import require_http_methods, require_POST

from .engine import office_engine
from .models import Agent, ApprovalRequest, Desk, SkillDefinition, WorkItem


def staff_required(view_func):
    """Protect office APIs from anonymous and non-staff users."""
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        user = getattr(request, "user", None)
        if not user or not user.is_authenticated or not user.is_staff:
            return JsonResponse(
                {"ok": False, "error": "برای مدیریت اتاق فرمان باید با حساب staff وارد شوید."},
                status=403,
            )
        return view_func(request, *args, **kwargs)
    return _wrapped


_OFFICE_DB_LOCK = threading.Lock()

# در وضعیت فعلی هیچ کاری به مدیر ارجاع نمی‌شود مگر با پرچم صریح require_manager_approval
ALLOW_MANAGER_APPROVAL_BY_DEFAULT = False


def _parse_json_body(request) -> Dict[str, Any]:
    if not request.body:
        return {}
    try:
        parsed = json.loads(request.body.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _parse_finite_float(value: Any, field_name: str, default: float = 0.0) -> float:
    try:
        parsed = float(default if value in (None, "") else value)
    except (TypeError, ValueError):
        raise ValueError(f"مقدار {field_name} باید عددی باشد.")
    if not math.isfinite(parsed):
        raise ValueError(f"مقدار {field_name} باید عدد محدود و معتبر باشد.")
    return parsed


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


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
    for attr in ("PENDING", "QUEUED", "OPEN", "NEW"):
        val = getattr(WorkItem.State, attr, None)
        if val is not None and val not in states:
            states.append(val)
    if not states:
        excluded = {
            getattr(WorkItem.State, "COMPLETED", "completed"),
            getattr(WorkItem.State, "FAILED", "failed"),
            getattr(WorkItem.State, "CANCELLED", "cancelled"),
            getattr(WorkItem.State, "WAITING_APPROVAL", "waiting_approval"),
        }
        states = [choice[0] for choice in WorkItem.State.choices if choice[0] not in excluded]
    return states


def _agent_has_active_work(agent: Agent) -> bool:
    active_states = [
        WorkItem.State.IN_PROGRESS,
        WorkItem.State.APPROVED,
        WorkItem.State.WAITING_APPROVAL,
    ]
    return WorkItem.objects.filter(current_agent=agent, state__in=active_states).exists()


def _agent_has_any_work(agent: Agent) -> bool:
    return _agent_has_active_work(agent) or WorkItem.objects.filter(
        current_agent=agent,
        state=WorkItem.State.CREATED,
    ).exists()


def _agent_has_pending_approval(agent: Agent) -> bool:
    return ApprovalRequest.objects.filter(
        requested_by=agent,
        decision=ApprovalRequest.Decision.PENDING,
    ).exists()


def _reconcile_stuck_agent_status(agent: Agent) -> Agent:
    if agent.status in {Agent.Status.WORKING, Agent.Status.WAITING_APPROVAL}:
        has_active_execution = _agent_has_any_work(agent)
        has_pending_approval = _agent_has_pending_approval(agent)
        if not has_active_execution and not has_pending_approval:
            agent.status = Agent.Status.IDLE
            agent.current_activity = "آماده به کار"
            agent.save(update_fields=["status", "current_activity", "updated_at"])
    return agent


def _reconcile_stuck_agents_bulk(agents: List[Agent]) -> List[Agent]:
    active_states = [
        WorkItem.State.CREATED,
        WorkItem.State.IN_PROGRESS,
        WorkItem.State.APPROVED,
        WorkItem.State.WAITING_APPROVAL,
    ]
    working_ids = [
        a.id
        for a in agents
        if a.status in {Agent.Status.WORKING, Agent.Status.WAITING_APPROVAL}
    ]
    if not working_ids:
        return agents

    busy_agent_ids = set(
        WorkItem.objects.filter(
            current_agent_id__in=working_ids,
            state__in=active_states,
        ).values_list("current_agent_id", flat=True)
    )
    pending_approval_agent_ids = set(
        ApprovalRequest.objects.filter(
            requested_by_id__in=working_ids,
            decision=ApprovalRequest.Decision.PENDING,
        ).values_list("requested_by_id", flat=True)
    )
    busy_agent_ids.update(pending_approval_agent_ids)

    for agent in agents:
        if (
            agent.status in {Agent.Status.WORKING, Agent.Status.WAITING_APPROVAL}
            and agent.id not in busy_agent_ids
        ):
            agent.status = Agent.Status.IDLE
            agent.current_activity = "آماده به کار"
            agent.save(update_fields=["status", "current_activity", "updated_at"])

    return agents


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
    if not isinstance(data, dict):
        return None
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


def _extract_next_handoff_target_id(data: Dict[str, Any]) -> Optional[int]:
    if not isinstance(data, dict):
        return None
    for key in ("next_handoff_to_agent_id", "chained_handoff_to_agent_id"):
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


def _is_sensitive_action(
    skill_code: Optional[str] = None,
    target_agent: Optional[Agent] = None,
    payload: Optional[Dict[str, Any]] = None,
    title: str = "",
) -> bool:
    if isinstance(payload, dict) and payload.get("_manager_approval_granted") is True:
        return False
    explicitly_requested = isinstance(payload, dict) and payload.get("require_manager_approval") is True
    return bool(explicitly_requested or (ALLOW_MANAGER_APPROVAL_BY_DEFAULT and skill_code))


def _clean_text_for_channel(raw_text: str) -> str:
    if not raw_text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:3800]


def _format_gem_row(row: Any) -> str:
    if isinstance(row, str):
        return f"• {row.strip()}" if row.strip() else ""
    if not isinstance(row, dict):
        return ""

    symbol = str(row.get("symbol") or row.get("ticker") or row.get("coin") or "").strip()
    name = str(row.get("name") or row.get("title") or "").strip()
    network = str(row.get("network") or row.get("chain") or row.get("ecosystem") or "").strip()

    if symbol and name and symbol.lower() != name.lower():
        header = f"{name} ({symbol})"
    else:
        header = symbol or name or "کوین"

    details: List[str] = []
    if network:
        details.append(f"شبکه: {network}")

    for metric_key, label in (
        ("vol_to_mcap", "حجم/مارکت‌کپ"),
        ("volume_to_market_cap", "حجم/مارکت‌کپ"),
        ("price", "قیمت"),
        ("price_usd", "قیمت"),
        ("volume_24h", "حجم ۲۴h"),
        ("volume", "حجم"),
        ("market_cap", "مارکت‌کپ"),
        ("score", "امتیاز"),
    ):
        val = row.get(metric_key)
        if val is not None and str(val).strip() != "":
            details.append(f"{label}: {val}")

    meta_part = f" — {' | '.join(details)}" if details else ""
    return f"• {header}{meta_part}"


def _extract_previous_output_text(work_item: WorkItem, skill_result: Any) -> str:
    if skill_result is not None:
        data = getattr(skill_result, "data", None)
        if isinstance(data, dict):
            for key in ("text", "message", "content", "post", "caption", "summary", "digest"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    return _clean_text_for_channel(val)

            gems_list = data.get("gems")
            if isinstance(gems_list, list) and gems_list:
                lines = []
                intro_bits = []
                if data.get("network"):
                    intro_bits.append(f"شبکه: {data.get('network')}")
                if data.get("risk_profile"):
                    intro_bits.append(f"ریسک: {data.get('risk_profile')}")
                if data.get("min_vol_to_mcap") is not None:
                    intro_bits.append(f"حداقل نسبت حجم/مارکت‌کپ: {data.get('min_vol_to_mcap')}")
                if intro_bits:
                    lines.append(f"نتایج اسکن ({' | '.join(intro_bits)}):")

                for row in gems_list[:10]:
                    formatted = _format_gem_row(row)
                    if formatted:
                        lines.append(formatted)

                if lines:
                    return _clean_text_for_channel("\n".join(lines))

            for list_key in ("items", "news", "articles", "results", "headlines", "coins", "opportunities"):
                lst = data.get(list_key)
                if isinstance(lst, list) and lst:
                    lines = []
                    for row in lst[:8]:
                        if isinstance(row, dict):
                            t = (
                                row.get("title")
                                or row.get("headline")
                                or row.get("symbol")
                                or row.get("name")
                                or row.get("summary")
                                or ""
                            )
                            if t:
                                lines.append(f"• {str(t).strip()}")
                        elif isinstance(row, str) and row.strip():
                            lines.append(f"• {row.strip()}")
                    if lines:
                        return _clean_text_for_channel("\n".join(lines))

        summary = getattr(skill_result, "summary", None)
        if isinstance(summary, str) and summary.strip():
            return _clean_text_for_channel(summary)

    logs = work_item.output_log if isinstance(work_item.output_log, list) else []
    for entry in reversed(logs):
        if not isinstance(entry, dict):
            continue
        meta = entry.get("meta")
        if isinstance(meta, dict) and isinstance(meta.get("data"), dict):
            d = meta["data"]
            if isinstance(d.get("gems"), list) and d["gems"]:
                lines = [_format_gem_row(row) for row in d["gems"][:10]]
                lines = [ln for ln in lines if ln]
                if lines:
                    return _clean_text_for_channel("\n".join(lines))
            for key in ("text", "message", "content", "summary"):
                val = d.get(key)
                if isinstance(val, str) and val.strip():
                    return _clean_text_for_channel(val)

    fallback = str(work_item.title or "").strip()
    if isinstance(work_item.payload, dict):
        topic = str(work_item.payload.get("topic") or work_item.payload.get("symbol") or "").strip()
        if topic and topic not in fallback:
            fallback = f"{fallback} - {topic}".strip(" -")
    return _clean_text_for_channel(fallback)

def _create_sensitive_approval_if_needed(
    work_item: WorkItem,
    agent: Agent,
    skill_code: str,
    target_agent: Optional[Agent],
    payload: Dict[str, Any],
) -> Optional[ApprovalRequest]:
    if not _is_sensitive_action(
        skill_code=skill_code,
        target_agent=target_agent,
        payload=payload,
        title=work_item.title,
    ):
        return None

    existing = ApprovalRequest.objects.filter(
        work_item=work_item,
        decision=ApprovalRequest.Decision.PENDING,
    ).first()
    if existing:
        return existing

    action_label = "manager_gate"
    summary_text = (
        f"درخواست تایید مدیر برای اقدام حساس روی '{work_item.title}' توسط {agent.name}"
        + (f" به مقصد {target_agent.name}" if target_agent else "")
    )
    preview = {
        "work_item_id": work_item.id,
        "skill_code": skill_code,
        "from_agent_id": agent.id,
        "to_agent_id": target_agent.id if target_agent else None,
        "payload": payload,
    }

    approval = ApprovalRequest.objects.create(
        work_item=work_item,
        requested_by=agent,
        action_name=action_label,
        summary=summary_text[:300],
        preview_data=preview,
        decision=ApprovalRequest.Decision.PENDING,
    )

    waiting_state = getattr(WorkItem.State, "WAITING_APPROVAL", "waiting_approval")
    work_item.state = waiting_state
    work_item.save(update_fields=["state", "updated_at"])
    work_item.append_log(
        event="APPROVAL_REQUESTED",
        message=f"درخواست تاییدیه مدیر #{approval.id} برای اقدام حساس ثبت شد.",
        meta={
            "approval_id": approval.id,
            "from_agent_id": agent.id,
            "to_agent_id": target_agent.id if target_agent else None,
        },
    )

    agent.status = Agent.Status.WAITING_APPROVAL
    agent.current_activity = "در انتظار تایید مدیر"
    agent.save(update_fields=["status", "current_activity", "updated_at"])
    return approval


def _release_agent_if_not_waiting(agent: Agent, activity_text: str) -> None:
    if agent.status != Agent.Status.WAITING_APPROVAL:
        agent.status = Agent.Status.IDLE
        agent.current_activity = activity_text
        agent.save(update_fields=["status", "current_activity", "updated_at"])

def _build_rich_handoff_message(
    effective_payload: Dict[str, Any],
    extracted_text: str,
) -> str:
    parts: List[str] = []

    instruction = str(effective_payload.get("handoff_instruction") or "").strip()
    if instruction:
        parts.append(f"دستور: {instruction}")

    if extracted_text:
        parts.append(extracted_text.strip())

    # اگر متریک‌های آن‌چین در payload هستند و هنوز در متن نیامده‌اند، به متن اضافه شوند
    onchain_bits: List[str] = []
    for key, label in (
        ("exchange_netflow", "خالص جریان صرافی"),
        ("funding_rate_pct", "فاندینگ ریت (%)"),
        ("open_interest_change_pct", "تغییر Open Interest (%)"),
        ("whale_activity", "فعالیت نهنگ‌ها"),
    ):
        val = effective_payload.get(key)
        if val is not None and str(val).strip() != "":
            tag = f"{label}: {val}"
            if tag not in "\n".join(parts):
                onchain_bits.append(tag)

    if onchain_bits:
        parts.append("متریک‌های آن‌چین:\n• " + "\n• ".join(onchain_bits))

    return _clean_text_for_channel("\n\n".join(parts))

def _extract_gems_from_context(
    work_item: WorkItem,
    skill_result: Any,
    effective_payload: Dict[str, Any],
) -> List[Any]:
    if skill_result is not None:
        data = getattr(skill_result, "data", None)
        if isinstance(data, dict) and isinstance(data.get("gems"), list) and data["gems"]:
            return list(data["gems"])

    if isinstance(effective_payload, dict):
        if isinstance(effective_payload.get("gems"), list) and effective_payload["gems"]:
            return list(effective_payload["gems"])
        for val in effective_payload.values():
            if isinstance(val, dict) and isinstance(val.get("gems"), list) and val["gems"]:
                return list(val["gems"])

    logs = work_item.output_log if isinstance(work_item.output_log, list) else []
    for entry in reversed(logs):
        if isinstance(entry, dict):
            meta = entry.get("meta")
            if isinstance(meta, dict) and isinstance(meta.get("data"), dict):
                d = meta["data"]
                if isinstance(d.get("gems"), list) and d["gems"]:
                    return list(d["gems"])

    if isinstance(work_item.payload, dict) and isinstance(work_item.payload.get("gems"), list):
        return list(work_item.payload["gems"])

    return []

def _collect_accumulated_context(
    work_item: WorkItem,
    skill_code: str,
    agent: Agent,
    skill_result: Any,
    effective_payload: Dict[str, Any],
) -> Dict[str, Any]:
    prev_acc = (
        effective_payload.get("accumulated_context")
        if isinstance(effective_payload.get("accumulated_context"), dict)
        else {}
    )
    entries: List[Dict[str, Any]] = list(prev_acc.get("entries") or [])
    all_gems: List[Any] = list(prev_acc.get("gems") or [])
    merged_onchain: Dict[str, Any] = dict(prev_acc.get("onchain") or {})

    res_data = getattr(skill_result, "data", None) if skill_result is not None else {}
    if not isinstance(res_data, dict):
        res_data = {}

    step_text = _extract_previous_output_text(work_item, skill_result)
    step_gems = _extract_gems_from_context(work_item, skill_result, effective_payload)
    step_onchain = res_data.get("onchain") if isinstance(res_data.get("onchain"), dict) else {}

    if step_onchain:
        merged_onchain.update(step_onchain)

    seen_gem_keys = {
        json.dumps(g, sort_keys=True, ensure_ascii=False) if isinstance(g, dict) else str(g)
        for g in all_gems
    }
    for g in step_gems:
        gk = json.dumps(g, sort_keys=True, ensure_ascii=False) if isinstance(g, dict) else str(g)
        if gk not in seen_gem_keys:
            seen_gem_keys.add(gk)
            all_gems.append(g)

    entries.append(
        {
            "agent_id": agent.id,
            "agent_name": agent.name,
            "skill_code": skill_code,
            "work_item_id": work_item.id,
            "summary": getattr(skill_result, "summary", "") if skill_result is not None else "",
            "text": step_text,
            "gems_count": len(step_gems),
            "has_onchain": bool(step_onchain),
        }
    )

    return {
        "entries": entries,
        "gems": all_gems,
        "onchain": merged_onchain,
    }

def _execute_and_chain_handoff(
    work_item: WorkItem,
    agent: Agent,
    skill_code: str,
    payload: Dict[str, Any],
    chain_depth: int = 0,
    visited_agent_ids: Optional[set] = None,
    max_chain_depth: int = 6,
) -> Optional[Agent]:
    visited = set(visited_agent_ids or set())
    visited.add(agent.id)

    if chain_depth > max_chain_depth:
        work_item.append_log(
            event="CHAIN_LIMIT_REACHED",
            message=f"زنجیره ارجاع در عمق {chain_depth} متوقف شد.",
            meta={"agent_id": agent.id, "chain_depth": chain_depth},
        )
        return agent

    effective_payload = dict(payload) if isinstance(payload, dict) else {}
    if chain_depth > 0 and effective_payload.get("handoff_instruction"):
        instr = str(effective_payload["handoff_instruction"]).strip()
        effective_payload["instruction"] = instr
        if not effective_payload.get("topic"):
            effective_payload["topic"] = instr

    target_id = _extract_handoff_target_id(effective_payload)
    target_candidate = (
        Agent.objects.prefetch_related("skills")
        .filter(id=target_id)
        .exclude(id=agent.id)
        .first()
        if target_id
        else None
    )
    if target_candidate:
        _reconcile_stuck_agent_status(target_candidate)
        if (
            target_candidate.status in {
                Agent.Status.WORKING,
                Agent.Status.HANDOFF,
                Agent.Status.WAITING_APPROVAL,
                Agent.Status.OFFLINE,
            }
            or _agent_has_any_work(target_candidate)
            or _agent_has_pending_approval(target_candidate)
        ):
            work_item.append_log(
                event="HANDOFF_SKIPPED_BUSY_TARGET",
                message=f"ارجاع خودکار انجام نشد؛ کارمند مقصد {target_candidate.name} مشغول است یا تاییدیه باز دارد.",
                meta={"target_agent_id": target_candidate.id},
            )
            target_candidate = None

    if chain_depth == 0 and not effective_payload.get("_manager_approval_granted"):
        approval = _create_sensitive_approval_if_needed(
            work_item=work_item,
            agent=agent,
            skill_code=skill_code,
            target_agent=target_candidate,
            payload=effective_payload,
        )
        if approval is not None:
            return None

    res = office_engine.execute_skill(
        work_item=work_item,
        agent=agent,
        skill_code_name=skill_code,
        params=effective_payload,
    )
    work_item.refresh_from_db()
    if work_item.state == WorkItem.State.WAITING_APPROVAL:
        return None

    next_work_item: Optional[WorkItem] = None
    next_agent: Optional[Agent] = None
    next_skill_code: Optional[str] = None
    next_payload: Dict[str, Any] = {}

    with transaction.atomic():
        work_item.refresh_from_db()
        agent.refresh_from_db()

        success = bool(getattr(res, "success", False))
        if success:
            if work_item.state in {WorkItem.State.IN_PROGRESS, WorkItem.State.WAITING_APPROVAL}:
                work_item.state = WorkItem.State.COMPLETED
                work_item.save(update_fields=["state", "updated_at"])
                work_item.append_log(
                    event="COMPLETED",
                    message=f"تسک '{work_item.title}' توسط {agent.name} تکمیل شد.",
                    meta={"agent_id": agent.id, "skill": skill_code},
                )

            if (
                work_item.state == WorkItem.State.COMPLETED
                and target_candidate
                and target_candidate.id not in visited
            ):
                accumulated_ctx = _collect_accumulated_context(
                    work_item=work_item,
                    skill_code=skill_code,
                    agent=agent,
                    skill_result=res,
                    effective_payload=effective_payload,
                )

                combined_texts: List[str] = []
                for ent in accumulated_ctx["entries"]:
                    t = str(ent.get("text") or "").strip()
                    if t and t not in combined_texts:
                        combined_texts.append(t)

                aggregated_text = _clean_text_for_channel("\n\n".join(combined_texts))
                rich_message = _build_rich_handoff_message(effective_payload, aggregated_text)
                gems_list = accumulated_ctx["gems"]

                child_payload = dict(effective_payload)
                child_payload.pop("handoff_to_agent_id", None)
                child_payload["source_work_item_id"] = work_item.id
                child_payload["accumulated_context"] = accumulated_ctx
                child_payload["previous_output"] = aggregated_text
                child_payload["message_preview"] = rich_message

                if gems_list:
                    child_payload["gems"] = gems_list
                if accumulated_ctx["onchain"]:
                    child_payload["onchain"] = accumulated_ctx["onchain"]

                second_target_id = _extract_next_handoff_target_id(effective_payload)
                if second_target_id and second_target_id != target_candidate.id:
                    child_payload["handoff_to_agent_id"] = second_target_id
                    child_payload.pop("next_handoff_to_agent_id", None)

                final_msg = rich_message or aggregated_text
                if final_msg:
                    child_payload["message"] = final_msg
                    for txt_key in ("text", "content", "summary", "caption"):
                        if not child_payload.get(txt_key):
                            child_payload[txt_key] = final_msg

                child_title = (
                    str(effective_payload.get("handoff_instruction") or "").strip()
                    or f"{work_item.title} -> {target_candidate.name}"
                )

                next_work_item = WorkItem.objects.create(
                    title=child_title[:200],
                    current_agent=target_candidate,
                    payload=child_payload,
                )
                office_engine.handoff_work(
                    work_item=next_work_item,
                    from_agent=agent,
                    to_agent=target_candidate,
                    note=str(effective_payload.get("handoff_instruction") or "").strip()
                    or f"ارجاع خودکار از طریق هسته ایجنت توسط {agent.name} به {target_candidate.name}.",
                )

                watch_interval = int(agent.watch_interval_seconds or 0)
                candidate_skills = list(target_candidate.skills.values_list("code_name", flat=True)[:1])
                next_skill_code = candidate_skills[0] if candidate_skills else None

                if watch_interval > 0 and next_skill_code:
                    now_ts = int(timezone.now().timestamp())
                    focus_val = str(
                        child_payload.get("handoff_instruction")
                        or child_payload.get("topic")
                        or child_title
                    )[:80]
                    target_candidate.watch_skill_code = next_skill_code
                    target_candidate.watch_focus = f"WI#{next_work_item.id}@{now_ts}:{focus_val}"[:120]
                    target_candidate.watch_interval_seconds = watch_interval
                    target_candidate.current_activity = f"پایش فعال ({next_work_item.title}) هر {watch_interval}s"
                    target_candidate.save(
                        update_fields=[
                            "watch_skill_code",
                            "watch_focus",
                            "watch_interval_seconds",
                            "current_activity",
                            "updated_at",
                        ]
                    )

                if next_skill_code:
                    next_agent = target_candidate
                    next_payload = child_payload

            activity = (
                f"ارجاع شد و توسط {next_agent.name} اجرا شد"
                if next_agent
                else "تکمیل شد — آماده کار بعدی"
            )
            _release_agent_if_not_waiting(agent, activity)
        else:
            if work_item.state in {WorkItem.State.IN_PROGRESS, WorkItem.State.WAITING_APPROVAL}:
                work_item.state = WorkItem.State.FAILED
                work_item.save(update_fields=["state", "updated_at"])
            _release_agent_if_not_waiting(agent, "خطا در اجرای کار")

    if next_work_item and next_agent and next_skill_code:
        _reconcile_stuck_agent_status(next_agent)
        if next_agent.status not in {Agent.Status.WORKING, Agent.Status.HANDOFF}:
            deeper_agent = _execute_and_chain_handoff(
                work_item=next_work_item,
                agent=next_agent,
                skill_code=next_skill_code,
                payload=next_payload,
                chain_depth=chain_depth + 1,
                visited_agent_ids=visited,
                max_chain_depth=max_chain_depth,
            )
            return deeper_agent or next_agent
        return next_agent

    return None

def _run_single_work_item_for_agent(work_item: WorkItem, agent: Agent, skill_code: str) -> bool:
    payload = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}
    _execute_and_chain_handoff(
        work_item=work_item,
        agent=agent,
        skill_code=skill_code,
        payload=payload,
        chain_depth=0,
        visited_agent_ids=set(),
    )
    work_item.refresh_from_db()
    return work_item.state == WorkItem.State.COMPLETED


@staff_required
@require_http_methods(["GET"])
def office_state(request):
    desks = [_serialize_desk(d) for d in Desk.objects.select_related("agent").filter(is_active=True).order_by("id")]
    agents_qs = list(Agent.objects.prefetch_related("skills").select_related("desk").order_by("id"))
    _reconcile_stuck_agents_bulk(agents_qs)
    agents = [_serialize_agent(a) for a in agents_qs]

    skills = list(
        SkillDefinition.objects.filter(is_enabled=True).values(
            "id", "code_name", "title", "category", "description", "requires_approval"
        )
    )
    work_items = [
        _serialize_work_item(w)
        for w in WorkItem.objects.select_related("current_agent")
        .filter(current_agent__isnull=False)
        .order_by("-id")[:50]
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


@staff_required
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
    try:
        pos_x = _parse_finite_float(data.get("pos_x"), "pos_x")
        pos_y = _parse_finite_float(data.get("pos_y"), "pos_y")
    except ValueError as exc:
        return JsonResponse({"ok": False, "error": str(exc)}, status=400)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            if desk_type == Desk.DeskType.MANAGER:
                existing_mgr = Desk.objects.filter(desk_type=Desk.DeskType.MANAGER, is_active=True).first()
                if existing_mgr:
                    return JsonResponse({"ok": True, "desk": _serialize_desk(existing_mgr)}, status=200)

            desk = Desk.objects.create(
                name=name,
                desk_type=desk_type,
                pos_x=pos_x,
                pos_y=pos_y,
                is_active=_parse_bool(data.get("is_active"), default=True),
            )
    return JsonResponse({"ok": True, "desk": _serialize_desk(desk)}, status=201)


@staff_required
@require_http_methods(["GET", "POST"])
def agents_collection(request):
    if request.method == "GET":
        agents_qs = list(Agent.objects.prefetch_related("skills").select_related("desk").order_by("id"))
        _reconcile_stuck_agents_bulk(agents_qs)
        agents = [_serialize_agent(a) for a in agents_qs]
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
    if not isinstance(raw_skill_codes, list):
        return JsonResponse({"ok": False, "error": "فیلد skills باید آرایه‌ای از کد مهارت‌ها باشد."}, status=400)
    if len(raw_skill_codes) != 1:
        return JsonResponse({"ok": False, "error": "هر کارمند باید دقیقاً یک مهارت اختصاصی داشته باشد."}, status=400)
    single_skill_code = str(raw_skill_codes[0]).strip()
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

            existing_agent = Agent.objects.select_for_update().filter(desk=desk).first() if desk else None
            if existing_agent:
                _reconcile_stuck_agent_status(existing_agent)
                if (
                    existing_agent.status in {Agent.Status.WORKING, Agent.Status.HANDOFF, Agent.Status.WAITING_APPROVAL}
                    or _agent_has_any_work(existing_agent)
                    or _agent_has_pending_approval(existing_agent)
                ):
                    return JsonResponse(
                        {"ok": False, "error": "کارمند مشغول است یا درخواست تایید باز دارد؛ ابتدا کار جاری را تعیین تکلیف کنید."},
                        status=409,
                    )
                existing_agent.name = name
                existing_agent.role_title = role_title
                existing_agent.system_prompt = data.get("system_prompt", "")
                existing_agent.status = Agent.Status.IDLE
                existing_agent.current_activity = "آماده به کار"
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
                    status=Agent.Status.IDLE,
                    current_activity="آماده به کار",
                )

            agent.skills.set([matched_skill])

    return JsonResponse({"ok": True, "agent": _serialize_agent(agent)}, status=201)


@staff_required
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
                agent = get_object_or_404(
                    Agent.objects.select_for_update().prefetch_related("skills"), id=agent_id
                )
                _reconcile_stuck_agent_status(agent)

                if (
                    agent.status in {Agent.Status.WORKING, Agent.Status.HANDOFF, Agent.Status.WAITING_APPROVAL}
                    or _agent_has_any_work(agent)
                    or _agent_has_pending_approval(agent)
                ):
                    return JsonResponse(
                        {"ok": False, "error": "این کارمند هم‌اکنون مشغول انجام کار است یا تاییدیه باز دارد."},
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
            if agent and assigned_skill_code:
                # Reserve the agent before releasing the DB transaction so a
                # second web worker cannot start a competing task in the gap.
                agent.status = Agent.Status.WORKING
                agent.current_activity = "تسک جدید در صف اجرا"
                agent.save(update_fields=["status", "current_activity", "updated_at"])

    handed_off_to: Optional[Agent] = None
    if agent and assigned_skill_code:
        run_params = dict(merged_payload)
        run_params.update(params)
        handed_off_to = _execute_and_chain_handoff(
            work_item=work_item,
            agent=agent,
            skill_code=assigned_skill_code,
            payload=run_params,
            chain_depth=0,
            visited_agent_ids=set(),
        )

    work_item.refresh_from_db()

    response_payload: Dict[str, Any] = {
        "ok": True,
        "work_item": _serialize_work_item(work_item),
        "handed_off_to_agent_id": handed_off_to.id if handed_off_to else None,
    }
    return JsonResponse(response_payload, status=201)


@staff_required
@require_http_methods(["DELETE", "POST"])
def delete_work_item(request, work_item_id: int):
    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            work_item = get_object_or_404(WorkItem, id=work_item_id)
            deleted_id = work_item.id
            ApprovalRequest.objects.filter(work_item=work_item).delete()
            work_item.delete()

    return JsonResponse({"ok": True, "deleted_id": deleted_id})


@staff_required
@require_http_methods(["POST"])
def handoff_work_item(request):
    data = _parse_json_body(request)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            to_agent = get_object_or_404(
                Agent.objects.select_for_update().prefetch_related("skills"), id=data.get("to_agent_id")
            )
            from_agent_raw = data.get("from_agent_id")
            if from_agent_raw is not None and str(from_agent_raw).strip() != "":
                from_agent = get_object_or_404(Agent.objects.select_for_update(), id=from_agent_raw)
            else:
                from_agent = (
                    Agent.objects.exclude(id=to_agent.id).order_by("id").first() or to_agent
                )

            _reconcile_stuck_agent_status(to_agent)
            if to_agent.id != from_agent.id and (
                to_agent.status in {
                    Agent.Status.WORKING,
                    Agent.Status.HANDOFF,
                    Agent.Status.WAITING_APPROVAL,
                    Agent.Status.OFFLINE,
                }
                or _agent_has_any_work(to_agent)
                or _agent_has_pending_approval(to_agent)
            ):
                return JsonResponse(
                    {"ok": False, "error": "کارمند مقصد مشغول است یا درخواست تایید باز دارد."},
                    status=409,
                )

            note = (data.get("note") or "").strip()
            title = (data.get("title") or note or f"ارجاع به {to_agent.name}").strip()

            raw_wid = data.get("work_item_id")
            if raw_wid is not None and str(raw_wid).strip() != "":
                work_item = get_object_or_404(WorkItem.objects.select_for_update(), id=raw_wid)
                if work_item.current_agent_id != from_agent.id:
                    return JsonResponse(
                        {"ok": False, "error": "این پرونده متعلق به کارمند مبدا نیست."},
                        status=409,
                    )
                if work_item.state in {
                    WorkItem.State.COMPLETED,
                    WorkItem.State.FAILED,
                    WorkItem.State.REJECTED,
                    WorkItem.State.APPROVED,
                    WorkItem.State.WAITING_APPROVAL,
                }:
                    return JsonResponse(
                        {"ok": False, "error": "پرونده بسته شده یا منتظر تایید است و قابل ارجاع مجدد نیست."},
                        status=409,
                    )
            else:
                work_item = WorkItem.objects.create(
                    title=title,
                    current_agent=from_agent,
                    payload={"note": note, "handoff_to_agent_id": to_agent.id},
                )

            from_skills = list(from_agent.skills.values_list("code_name", flat=True)[:1])
            from_skill = from_skills[0] if from_skills else ""
            payload_copy = dict(work_item.payload) if isinstance(work_item.payload, dict) else {}

            approval = _create_sensitive_approval_if_needed(
                work_item=work_item,
                agent=from_agent,
                skill_code=from_skill,
                target_agent=to_agent if to_agent.id != from_agent.id else None,
                payload=payload_copy,
            )
            if approval is not None:
                return JsonResponse(
                    {
                        "ok": True,
                        "requires_approval": True,
                        "approval": _serialize_approval(approval),
                        "work_item": _serialize_work_item(work_item),
                        "from_agent": _serialize_agent(from_agent),
                        "to_agent": _serialize_agent(to_agent),
                    }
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

    _reconcile_stuck_agent_status(to_agent)
    to_skills = list(to_agent.skills.values_list("code_name", flat=True)[:1])
    if to_skills and to_agent.status not in {Agent.Status.WORKING, Agent.Status.HANDOFF}:
        _execute_and_chain_handoff(
            work_item=work_item,
            agent=to_agent,
            skill_code=to_skills[0],
            payload=payload_copy,
            chain_depth=0,
            visited_agent_ids={from_agent.id},
        )
        work_item.refresh_from_db()
        to_agent.refresh_from_db()

    return JsonResponse(
        {
            "ok": True,
            "work_item": _serialize_work_item(work_item),
            "from_agent": _serialize_agent(from_agent),
            "to_agent": _serialize_agent(to_agent),
        }
    )


@staff_required
@require_http_methods(["POST"])
def resolve_approval(request, approval_id: int):
    data = _parse_json_body(request)
    if "approved" not in data:
        return JsonResponse(
            {"ok": False, "error": "فیلد بولین 'approved' الزامی است."},
            status=400,
        )

    if not isinstance(data["approved"], bool):
        return JsonResponse(
            {"ok": False, "error": "فیلد 'approved' باید مقدار بولی true یا false داشته باشد."},
            status=400,
        )
    approved = data["approved"]
    manager_note = (data.get("manager_note") or "").strip()

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            approval = get_object_or_404(
                ApprovalRequest.objects.select_for_update().select_related("work_item", "requested_by"),
                id=approval_id,
            )
            if approval.decision != ApprovalRequest.Decision.PENDING:
                return JsonResponse(
                    {"ok": False, "error": "این درخواست قبلاً تعیین تکلیف شده است."},
                    status=400,
                )

            target_agent_id = approval.requested_by_id
            if isinstance(approval.preview_data, dict):
                target_agent_id = (
                    approval.preview_data.get("to_agent_id")
                    or approval.preview_data.get("from_agent_id")
                    or target_agent_id
                )

            resume_preview = approval.preview_data if isinstance(approval.preview_data, dict) else {}
            resume_skill_code = str(resume_preview.get("skill_code") or "")
            resume_agent_id = resume_preview.get("from_agent_id") or approval.requested_by_id
            resume_payload = resume_preview.get("payload") if isinstance(resume_preview.get("payload"), dict) else {}
            work_item = office_engine.resolve_approval(
                approval=approval,
                approved=approved,
                manager_note=manager_note,
            )
            work_item.append_log(
                event="MANAGER_DECISION",
                message=(
                    f"تاییدیه مدیر روی #{approval.id} از طریق هسته AI به کارمند ارسال شد."
                    if approved
                    else f"رد درخواست #{approval.id} توسط مدیر از طریق هسته AI به کارمند اعلام شد."
                ),
                meta={
                    "approval_id": approval.id,
                    "approved": approved,
                    "to_agent_id": target_agent_id,
                },
            )
            approval.refresh_from_db()

    # Explicit manager gates pause before the requested skill. Resume only
    # after an approval, carrying a one-shot approval marker in the payload.
    if approved and approval.action_name == "manager_gate" and resume_skill_code and resume_agent_id:
        resume_agent = Agent.objects.filter(id=resume_agent_id).first()
        if resume_agent:
            resume_payload = dict(resume_payload)
            resume_payload.pop("require_manager_approval", None)
            resume_payload["_manager_approval_granted"] = True
            _execute_and_chain_handoff(
                work_item=work_item,
                agent=resume_agent,
                skill_code=resume_skill_code,
                payload=resume_payload,
                chain_depth=0,
                visited_agent_ids=set(),
            )
            work_item.refresh_from_db()

    return JsonResponse(
        {
            "ok": True,
            "approval": _serialize_approval(approval),
            "work_item": _serialize_work_item(work_item),
        }
    )


@staff_required
@require_http_methods(["POST"])
def configure_agent_watch(request, agent_id: int):
    data = _parse_json_body(request)
    try:
        interval = int(data.get("interval_seconds", 0) or 0)
    except (TypeError, ValueError):
        return JsonResponse({"ok": False, "error": "interval_seconds باید عدد صحیح باشد."}, status=400)
    if interval < 0 or interval > 86400 or (0 < interval < 5):
        return JsonResponse(
            {"ok": False, "error": "فاصله پایش باید صفر (خاموش) یا بین ۵ تا ۸۶۴۰۰ ثانیه باشد."},
            status=400,
        )
    requested_skill_code = (data.get("skill_code") or "").strip()
    work_item_id = data.get("work_item_id")
    focus = (data.get("focus") or "").strip()
    handoff_target_id = _extract_handoff_target_id(data)

    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            agent = get_object_or_404(Agent, id=agent_id)
            _reconcile_stuck_agent_status(agent)
            assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])

            if interval <= 0:
                # یافتن تسک مادر و زنجیره ایجنت‌های ارجاعی برای توقف کامل پایش زنجیره‌ای
                target_work = None
                if work_item_id is not None and str(work_item_id).strip() != "":
                    target_work = WorkItem.objects.filter(id=work_item_id).first()
                if not target_work:
                    target_work, _, _ = _parse_watch_meta(agent)

                chained_agent_ids = set()
                if target_work and isinstance(target_work.payload, dict):
                    p_dict = dict(target_work.payload)
                    for k in ("handoff_to_agent_id", "next_handoff_to_agent_id", "chained_handoff_to_agent_id"):
                        raw_id = p_dict.pop(k, None)
                        if raw_id is not None and str(raw_id).strip().isdigit():
                            chained_agent_ids.add(int(raw_id))
                    target_work.payload = p_dict
                    target_work.save(update_fields=["payload", "updated_at"])

                if chained_agent_ids:
                    Agent.objects.filter(id__in=chained_agent_ids).update(
                        watch_skill_code="",
                        watch_focus="",
                        watch_interval_seconds=0,
                        current_activity="پایش زنجیره‌ای متوقف شد",
                        updated_at=timezone.now(),
                    )
                    if target_work:
                        WorkItem.objects.filter(
                            current_agent_id__in=chained_agent_ids,
                            title__startswith=f"[پایش #{target_work.id}]",
                        ).exclude(state__in=["completed", "failed", "cancelled"]).update(
                            state="cancelled",
                            updated_at=timezone.now(),
                        )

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
                return JsonResponse(
                    {
                        "ok": True,
                        "agent": _serialize_agent(agent),
                        "stopped_chained_agent_ids": list(chained_agent_ids),
                    }
                )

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
                selected_work = WorkItem.objects.filter(id=work_item_id, current_agent=agent).first()
                if not selected_work:
                    return JsonResponse(
                        {"ok": False, "error": "این تسک متعلق به این کارمند نیست یا یافت نشد."},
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
                ) or WorkItem.objects.filter(current_agent=agent).order_by("-id").first()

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
                or payload_dict.get("handoff_instruction")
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
        base_work = WorkItem.objects.filter(id=work_item_id, current_agent=agent).first()

    if not base_work:
        base_work = (
            WorkItem.objects.filter(current_agent=agent)
            .exclude(title__startswith="[پایش #")
            .order_by("-id")
            .first()
            or WorkItem.objects.filter(current_agent=agent).order_by("-id").first()
        )

    return base_work, started_ts, focus_val


@staff_required
@require_http_methods(["POST"])
def office_tick(request):
    if not _OFFICE_DB_LOCK.acquire(blocking=False):
        return JsonResponse({"ok": True, "triggered": [], "skipped": "busy"})

    now = timezone.now()
    now_ts = int(now.timestamp())
    run_queue = []
    try:
        agents = list(
            Agent.objects.prefetch_related("skills")
            .filter(watch_interval_seconds__gt=0)
            .exclude(watch_skill_code="")
        )
        _reconcile_stuck_agents_bulk(agents)
        due_tasks = []

        for agent in agents:
            if (
                agent.status in {Agent.Status.WORKING, Agent.Status.HANDOFF, Agent.Status.WAITING_APPROVAL}
                or _agent_has_any_work(agent)
                or _agent_has_pending_approval(agent)
            ):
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
            if (now - reference_time).total_seconds() >= agent.watch_interval_seconds:
                due_tasks.append((agent.id, only_skill, base_work.id, focus_val))

        # Create run records and reserve each agent while holding the short lock.
        for agent_id, skill_code, base_work_id, focus_val in due_tasks:
            with transaction.atomic():
                agent = Agent.objects.select_for_update().filter(id=agent_id).first()
                base_work = WorkItem.objects.filter(id=base_work_id).first()
                if not agent or not base_work:
                    continue
                if (
                    agent.status in {Agent.Status.WORKING, Agent.Status.HANDOFF, Agent.Status.WAITING_APPROVAL}
                    or _agent_has_any_work(agent)
                    or _agent_has_pending_approval(agent)
                ):
                    continue
                base_payload = dict(base_work.payload) if isinstance(base_work.payload, dict) else {}
                resolved_focus = (
                    focus_val
                    or base_payload.get("handoff_instruction")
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
                run_item = WorkItem.objects.create(
                    title=f"[پایش #{base_work.id}] {base_work.title}"[:200],
                    current_agent=agent,
                    payload=payload,
                    state=WorkItem.State.IN_PROGRESS,
                )
                run_item.append_log(
                    event="AUTO_WATCH_START",
                    message=f"اجرای دوره‌ای تسک #{base_work.id} ('{base_work.title}') توسط {agent.name}.",
                    meta={"agent_id": agent.id, "skill": skill_code, "source_work_item_id": base_work.id},
                )
                agent.status = Agent.Status.WORKING
                agent.current_activity = f"پایش خودکار: {base_work.title}"
                agent.watch_focus = f"WI#{base_work.id}@{now_ts}:{resolved_focus}"[:120]
                agent.save(update_fields=["status", "current_activity", "watch_focus", "updated_at"])
                run_queue.append((agent, run_item, skill_code, payload, base_work.id))
    finally:
        _OFFICE_DB_LOCK.release()

    triggered = []
    for agent, run_item, skill_code, payload, base_work_id in run_queue:
        try:
            handed_off_to = _execute_and_chain_handoff(
                work_item=run_item,
                agent=agent,
                skill_code=skill_code,
                payload=payload,
                chain_depth=0,
                visited_agent_ids=set(),
            )
            run_item.refresh_from_db()
            triggered.append(
                {
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "work_item_id": run_item.id,
                    "source_work_item_id": base_work_id,
                    "handed_off_to_agent_id": handed_off_to.id if handed_off_to else None,
                    "success": run_item.state == WorkItem.State.COMPLETED,
                    "waiting_approval": run_item.state == WorkItem.State.WAITING_APPROVAL,
                    "summary": f"پایش #{base_work_id} اجرا شد",
                }
            )
        except Exception as exc:
            run_item.state = WorkItem.State.FAILED
            run_item.save(update_fields=["state", "updated_at"])
            office_engine.set_agent_state(agent, Agent.Status.IDLE, "خطا در اجرای پایش")
            run_item.append_log("AUTO_WATCH_ERROR", str(exc), {"agent_id": agent.id})
            triggered.append({"agent_id": agent.id, "work_item_id": run_item.id, "success": False, "error": str(exc)})

    return JsonResponse({"ok": True, "triggered": triggered})


@staff_required
@require_POST
def agent_process_queue(request, agent_id: int):
    if not _OFFICE_DB_LOCK.acquire(blocking=False):
        return JsonResponse({"ok": True, "processed": 0, "skipped": "busy"})

    try:
        with transaction.atomic():
            agent = (
                Agent.objects.select_for_update()
                .prefetch_related("skills")
                .filter(id=agent_id)
                .first()
            )
            if not agent:
                return JsonResponse({"ok": False, "error": "کارمند یافت نشد."}, status=404)
            _reconcile_stuck_agent_status(agent)
            if (
                agent.status in {Agent.Status.WORKING, Agent.Status.HANDOFF, Agent.Status.WAITING_APPROVAL}
                or _agent_has_active_work(agent)
                or _agent_has_pending_approval(agent)
            ):
                return JsonResponse({"ok": True, "processed": 0, "skipped": "agent_busy"})

            assigned_skills = list(agent.skills.values_list("code_name", flat=True)[:1])
            skill_code = assigned_skills[0] if assigned_skills else (agent.watch_skill_code or "")
            if not skill_code:
                return JsonResponse({"ok": False, "error": "مهارتی برای این کارمند ثبت نشده است."}, status=400)

            pending_items = list(
                WorkItem.objects.select_for_update()
                .filter(current_agent=agent, state=WorkItem.State.CREATED)
                .order_by("id")[:3]
            )
            if pending_items:
                agent.status = Agent.Status.WORKING
                agent.current_activity = "در حال پردازش صف"
                agent.save(update_fields=["status", "current_activity", "updated_at"])
    finally:
        _OFFICE_DB_LOCK.release()

    processed = 0
    for item in pending_items:
        if _run_single_work_item_for_agent(item, agent, skill_code):
            processed += 1
        agent.refresh_from_db()
        if agent.status == Agent.Status.WAITING_APPROVAL:
            break

    return JsonResponse({"ok": True, "processed": processed, "agent_id": agent_id})


@staff_required
@require_http_methods(["DELETE", "POST"])
def fire_agent(request, agent_id: int):
    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            agent = get_object_or_404(Agent.objects.select_for_update(), id=agent_id)
            has_pending_approval = ApprovalRequest.objects.filter(
                requested_by=agent,
                decision=ApprovalRequest.Decision.PENDING,
            ).exists()
            has_active_work = WorkItem.objects.filter(
                current_agent=agent,
                state__in=[
                    WorkItem.State.CREATED,
                    WorkItem.State.IN_PROGRESS,
                    WorkItem.State.APPROVED,
                    WorkItem.State.WAITING_APPROVAL,
                ],
            ).exists()
            if has_pending_approval or has_active_work or agent.status in {
                Agent.Status.WORKING, Agent.Status.HANDOFF, Agent.Status.WAITING_APPROVAL
            }:
                return JsonResponse(
                    {"ok": False, "error": "این کارمند کار فعال یا تاییدیه باز دارد؛ ابتدا تسک را تکمیل/رد کنید."},
                    status=409,
                )

            fired_id = agent.id
            fired_name = agent.name
            freed_desk = agent.desk

            agent.desk = None
            agent.skills.clear()
            agent.watch_skill_code = ""
            agent.watch_focus = ""
            agent.watch_interval_seconds = 0
            agent.save(
                update_fields=[
                    "desk",
                    "watch_skill_code",
                    "watch_focus",
                    "watch_interval_seconds",
                    "updated_at",
                ]
            )

            WorkItem.objects.filter(current_agent=agent).update(current_agent=None)
            ApprovalRequest.objects.filter(requested_by=agent).update(requested_by=None)
            agent.delete()

    return JsonResponse(
        {
            "ok": True,
            "fired_id": fired_id,
            "fired_name": fired_name,
            "freed_desk_id": freed_desk.id if freed_desk else None,
        }
    )


@staff_required
@require_http_methods(["DELETE", "POST"])
def delete_desk(request, desk_id: int):
    with _OFFICE_DB_LOCK:
        with transaction.atomic():
            desk = get_object_or_404(Desk, id=desk_id)
            if desk.desk_type == Desk.DeskType.MANAGER:
                return JsonResponse(
                    {"ok": False, "error": "میز مدیریت قابل حذف نیست."},
                    status=400,
                )

            deleted_id = desk.id
            assigned_agent = getattr(desk, "agent", None)
            if assigned_agent:
                assigned_agent.desk = None
                assigned_agent.save(update_fields=["desk", "updated_at"])

            desk.delete()

    return JsonResponse({"ok": True, "deleted_id": deleted_id})