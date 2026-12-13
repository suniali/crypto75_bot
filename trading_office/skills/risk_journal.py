from typing import Any, Dict
from .base import BaseSkill, SkillResult, register_skill


def _safe_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


@register_skill
class PositionSizeCalculatorSkill(BaseSkill):
    name = "position_size_calculator"
    title = "محاسبه حجم معامله بر اساس ریسک"
    category = "risk"
    description = "محاسبه حجم پیشنهادی بر اساس بالانس، درصد ریسک و فاصله استاپ."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "balance": _safe_float(params.get("balance"), 1000.0),
            "risk_pct": _safe_float(params.get("risk_pct"), 1.0),
            "stop_distance": _safe_float(params.get("stop_distance"), 0.0),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        stop_dist = params["stop_distance"]
        if stop_dist <= 0:
            return SkillResult(
                success=False,
                summary="فاصله حد ضرر نامعتبر است.",
                error="stop_distance باید بزرگ‌تر از صفر باشد.",
            )

        risk_amount = params["balance"] * (params["risk_pct"] / 100.0)
        suggested_units = round(risk_amount / stop_dist, 4)

        return SkillResult(
            success=True,
            summary=f"حداکثر ریسک مجاز {risk_amount:.2f} و حجم پیشنهادی {suggested_units} محاسبه شد.",
            data={
                "risk_amount": risk_amount,
                "suggested_units": suggested_units,
                "risk_pct": params["risk_pct"],
            },
        )


@register_skill
class TradeJournalRecorderSkill(BaseSkill):
    name = "trade_journal_recorder"
    title = "ثبت گزارش و یادداشت در ژورنال"
    category = "journal"
    description = "ثبت سوابق بررسی‌ها، تصمیم‌ها و یادداشت‌ها در payload پرونده برای بایگانی و بررسی."
    requires_approval = False

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        ctx = context if isinstance(context, dict) else {}
        note = (
            params.get("note")
            or params.get("topic")
            or ctx.get("topic")
            or "ثبت گزارش تحلیلی/عملیاتی در ژورنال."
        )
        symbol = (
            params.get("symbol")
            or params.get("pair")
            or ctx.get("symbol")
            or ctx.get("pair")
            or ctx.get("topic")
            or "GENERAL"
        )
        entry = {
            "symbol": str(symbol).upper(),
            "note": str(note),
            "tags": params.get("tags", ["office", "log"]),
        }
        return SkillResult(
            success=True,
            summary=f"گزارش مربوط به {symbol} در ژورنال ثبت شد.",
            data={"journal_entry": entry},
        )