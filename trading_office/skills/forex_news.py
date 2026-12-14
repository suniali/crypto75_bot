import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
from .base import BaseSkill, SkillResult, register_skill
from .net_utils import http_get_text


DEFAULT_FEEDS = {
    "crypto": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "forex": "https://www.forexlive.com/feed/news",
}


def _parse_rss(url: str, limit: int = 5) -> List[Dict[str, str]]:
    xml_text = http_get_text(
        url,
        headers={"User-Agent": "JarvisTradingOffice/1.0"},
        timeout=10,
    )
    xml_bytes = xml_text.encode("utf-8")

    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, str]] = []
    for item in root.findall(".//item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        if title:
            items.append({"headline": title, "link": link, "published_at": pub_date})
    return items


@register_skill
class RealNewsAggregatorSkill(BaseSkill):
    name = "news_aggregator"
    title = "جمع‌آوری اخبار زنده کریپتو و فارکس"
    category = "news"
    description = "دریافت آخرین تیترهای خبری واقعی از فیدهای کریپتو و فارکس."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        market = str(params.get("market", "all")).strip().lower()
        if market not in {"all", "crypto", "forex"}:
            raise ValueError("market فقط می‌تواند all، crypto یا forex باشد.")
        limit = int(params.get("limit", 4))
        return {"market": market, "limit": max(1, min(limit, 20))}

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        market = params["market"]
        limit = params["limit"]
        collected: List[Dict[str, Any]] = []
        errors: List[str] = []

        targets = (
            DEFAULT_FEEDS.items()
            if market == "all"
            else [(market, DEFAULT_FEEDS.get(market, DEFAULT_FEEDS["crypto"]))]
        )

        for mkt_name, feed_url in targets:
            try:
                rows = _parse_rss(feed_url, limit=limit)
                for r in rows:
                    r["market"] = mkt_name
                    collected.append(r)
            except Exception as exc:
                errors.append(f"{mkt_name}: {exc}")

        if not collected and errors:
            return SkillResult(
                success=False,
                summary="دریافت اخبار ناموفق بود.",
                error=" | ".join(errors),
            )

        return SkillResult(
            success=True,
            summary=f"{len(collected)} خبر زنده از بازار ({market}) دریافت شد.",
            data={"news": collected, "feed_errors": errors},
        )

@register_skill
class EconomicCalendarMonitorSkill(BaseSkill):
    name = "economic_calendar_monitor"
    title = "رصد تقویم اقتصادی و اخبار پرنوسان"
    category = "forex"
    description = "بررسی رویدادهای اقتصادی مهم (CPI، نرخ بهره، NFP و غیره) و هشدار نوسان."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_flag = params.get("only_high_impact", True)
        if isinstance(raw_flag, bool):
            only_high_impact = raw_flag
        elif isinstance(raw_flag, (int, float)):
            only_high_impact = bool(raw_flag)
        else:
            only_high_impact = str(raw_flag).strip().lower() in {"1", "true", "yes", "on"}
        currency = str(params.get("currency", "USD")).strip().upper()
        if not currency or len(currency) > 10 or not currency.isalpha():
            raise ValueError("currency باید کد معتبر ارزی باشد.")
        return {"currency": currency, "only_high_impact": only_high_impact}

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        currency = params["currency"]
        # No calendar provider is configured. Returning fictional events with
        # fixed times can cause unsafe decisions, so report unavailable instead.
        return SkillResult(
            success=False,
            summary=f"تقویم اقتصادی زنده برای {currency} هنوز متصل نشده است.",
            data={"currency": currency, "calendar_events": [], "available": False},
            error="برای این مهارت منبع تقویم اقتصادی معتبر پیکربندی نشده است.",
        )
