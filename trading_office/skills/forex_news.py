from typing import Any, Dict, List
from .base import BaseSkill, SkillResult, register_skill


@register_skill
class ForexDataSnapshotSkill(BaseSkill):
    name = "fetch_forex_data"
    title = "دریافت داده‌های فارکس و نمای کلی بازار"
    category = "forex"
    description = "دریافت قیمت، نوسان و نمای کلی جفت‌ارزهای فارکس، طلا یا شاخص دلار."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "pair": str(params.get("pair", "EURUSD")).upper(),
            "timeframe": str(params.get("timeframe", "H1")).upper(),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        # TODO: اتصال به MT5 یا ارائه‌دهنده داده فارکس
        snapshot = {
            "pair": params["pair"],
            "timeframe": params["timeframe"],
            "trend": "range_to_bullish",
            "atr_pips": 28.5,
            "key_levels": {"support": 1.0810, "resistance": 1.0920},
        }
        return SkillResult(
            success=True,
            summary=f"نمای کلی {params['pair']} در تایم {params['timeframe']} دریافت شد.",
            data={"forex_snapshot": snapshot},
        )


@register_skill
class EconomicCalendarMonitorSkill(BaseSkill):
    name = "economic_calendar_monitor"
    title = "رصد تقویم اقتصادی و اخبار پرنوسان"
    category = "forex"
    description = "بررسی رویدادهای اقتصادی مهم (CPI، نرخ بهره، NFP و غیره) و هشدار نوسان."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "currency": str(params.get("currency", "USD")).upper(),
            "only_high_impact": bool(params.get("only_high_impact", True)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        # TODO: اتصال به تقویم اقتصادی
        events: List[Dict[str, Any]] = [
            {"currency": "USD", "title": "Core CPI m/m", "impact": "high", "time_utc": "13:30"},
            {"currency": "USD", "title": "FOMC Press Conference", "impact": "high", "time_utc": "19:30"},
        ]
        if params["only_high_impact"]:
            events = [e for e in events if e["impact"].lower() == "high"]

        return SkillResult(
            success=True,
            summary=f"{len(events)} رویداد مهم تقویم اقتصادی برای {params['currency']} پیدا شد.",
            data={"calendar_events": events},
        )


@register_skill
class NewsImpactSummarizerSkill(BaseSkill):
    name = "news_impact_summarizer"
    title = "خلاصه‌سازی و سنجش اهمیت اخبار"
    category = "news"
    description = "خلاصه‌سازی اخبار جمع‌آوری‌شده و دسته‌بندی آن‌ها از نظر تأثیر احتمالی."
    requires_approval = False

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        raw_news = params.get("news") or context.get("news_aggregator", {}).get("news", [])
        summarized = [
            {
                "headline": item.get("headline", ""),
                "impact": item.get("impact", "medium"),
                "takeaway": "نیاز به توجه به واکنش قیمت در زمان انتشار خبر و مدیریت حجم.",
            }
            for item in raw_news
        ]
        return SkillResult(
            success=True,
            summary=f"{len(summarized)} خبر خلاصه و دسته‌بندی شد.",
            data={"news_summary": summarized},
        )