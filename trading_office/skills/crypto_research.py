from typing import Any, Dict, List
from .base import BaseSkill, SkillResult, register_skill


@register_skill
class GemOpportunityScannerSkill(BaseSkill):
    name = "gem_opportunity_scanner"
    title = "یافتن کوین‌ها و پروژه‌های مستعد رشد"
    category = "crypto"
    description = "فیلتر کردن کوین‌ها بر اساس رشد حجم، ترند فعال، نقدینگی و شکست مقاومت."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "sector": params.get("sector", "all"),  # all, ai, l2, defi, rwa
            "min_liquidity_usd": float(params.get("min_liquidity_usd", 500_000)),
            "limit": int(params.get("limit", 5)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        # TODO: اتصال به CoinGecko / CoinMarketCap / DEX یا صرافی برای فیلتر واقعی
        candidates: List[Dict[str, Any]] = [
            {
                "symbol": "RENDER",
                "sector": "ai",
                "volume_spike_pct": 142.0,
                "liquidity_usd": 18_500_000,
                "signal": "افزایش حجم همراه با عبور از محدوده مقاومتی",
            },
            {
                "symbol": "ONDO",
                "sector": "rwa",
                "volume_spike_pct": 96.5,
                "liquidity_usd": 12_200_000,
                "signal": "تداوم جریان ورودی سرمایه و ترند فعال",
            },
        ]

        if params["sector"] != "all":
            filtered = [
                c for c in candidates
                if c["sector"] == params["sector"] and c["liquidity_usd"] >= params["min_liquidity_usd"]
            ]
        else:
            filtered = [c for c in candidates if c["liquidity_usd"] >= params["min_liquidity_usd"]]

        filtered = filtered[: params["limit"]]
        return SkillResult(
            success=True,
            summary=f"{len(filtered)} پروژه مستعد رشد برای بخش '{params['sector']}' پیدا شد.",
            data={"sector": params["sector"], "gems": filtered},
        )


@register_skill
class OnchainMetricsAnalyzerSkill(BaseSkill):
    name = "onchain_metrics_analyzer"
    title = "تحلیل داده‌های آن‌چین"
    category = "crypto"
    description = "بررسی جریان ورودی/خروج صرافی‌ها، فاندینگ ریت، اوپن اینترست و حرکت کیف‌پول‌ها."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "symbol": str(params.get("symbol", "BTC")).upper(),
            "window": params.get("window", "24h"),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        symbol = params["symbol"]
        window = params["window"]

        # TODO: اتصال به CryptoQuant / Glassnode / Coinglass / API آن‌چین
        metrics = {
            "symbol": symbol,
            "window": window,
            "exchange_netflow": "outflow",  # outflow / inflow / neutral
            "funding_rate_pct": 0.012,
            "open_interest_change_pct": 6.4,
            "whale_activity": "accumulation",
        }
        return SkillResult(
            success=True,
            summary=f"گزارش آن‌چین {symbol} در بازه {window} آماده شد (جریان خالص: خروج از صرافی).",
            data={"onchain": metrics},
        )


@register_skill
class TokenUnlockCatalystTrackerSkill(BaseSkill):
    name = "token_unlock_and_catalyst_tracker"
    title = "رصد آنلاک توکن و کاتالیزورهای کریپتو"
    category = "crypto"
    description = "بررسی آنلاک توکن‌ها، آپدیت شبکه، لیست شدن یا رویدادهای مهم پروژه‌ها."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"days_ahead": int(params.get("days_ahead", 7))}

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        days = params["days_ahead"]
        # TODO: اتصال به تقویم آنلاک و رویدادهای پروژه‌ها
        events = [
            {"symbol": "ARB", "event": "Token Unlock", "in_days": 3, "impact": "medium"},
            {"symbol": "ETH", "event": "Network Upgrade / Ecosystem Focus", "in_days": 5, "impact": "high"},
        ]
        upcoming = [e for e in events if e["in_days"] <= days]
        return SkillResult(
            success=True,
            summary=f"{len(upcoming)} رویداد یا آنلاک در {days} روز آینده شناسایی شد.",
            data={"days_ahead": days, "events": upcoming},
        )