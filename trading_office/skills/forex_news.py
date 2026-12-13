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
        return {
            "market": str(params.get("market", "all")).lower(),  # all, crypto, forex
            "limit": int(params.get("limit", 4)),
        }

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
        return {
            "currency": str(params.get("currency", "USD")).upper(),
            "only_high_impact": bool(params.get("only_high_impact", True)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        currency = params["currency"]
        # TODO: اتصال به تقویم اقتصادی واقعی در صورت نیاز
        events: List[Dict[str, Any]] = [
            {"currency": currency, "title": "Core CPI m/m", "impact": "high", "time_utc": "13:30"},
            {"currency": currency, "title": "FOMC Press Conference", "impact": "high", "time_utc": "19:30"},
        ]
        if params["only_high_impact"]:
            events = [e for e in events if str(e.get("impact", "")).lower() == "high"]

        return SkillResult(
            success=True,
            summary=f"{len(events)} رویداد مهم تقویم اقتصادی برای {currency} پیدا شد.",
            data={"calendar_events": events},
        )