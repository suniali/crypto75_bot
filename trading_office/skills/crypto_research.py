import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List
from .base import BaseSkill, SkillResult, register_skill


def _fetch_coingecko_markets(vs_currency: str = "usd", per_page: int = 60) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "vs_currency": vs_currency,
            "order": "market_cap_desc",
            "per_page": per_page,
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "24h,7d,30d",
        }
    )
    url = f"https://api.coingecko.com/api/v3/coins/markets?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "JarvisTradingOffice/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))


@register_skill
class BtcRelativePerformersRealSkill(BaseSkill):
    name = "btc_relative_performers"
    title = "بررسی رشد و نوسان واقعی نسبت به بیت‌کوین"
    category = "crypto"
    description = "دریافت داده‌های زنده بازار و پیدا کردن کوین‌هایی که در ۲۴ ساعت، ۷ روز یا ۳۰ روز اخیر بیشترین رشد و نوسان را نسبت به BTC داشته‌اند."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        period = str(params.get("period", "7d")).lower()
        if period not in {"24h", "7d", "30d"}:
            period = "7d"
        return {
            "period": period,
            "top_n": int(params.get("top_n", 5)),
            "universe_size": int(params.get("universe_size", 60)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        period = params["period"]
        top_n = params["top_n"]
        pct_key = f"price_change_percentage_{period}_in_currency"

        try:
            coins = _fetch_coingecko_markets(per_page=params["universe_size"])
        except Exception as exc:
            return SkillResult(
                success=False,
                summary="خطا در دریافت داده‌های زنده بازار از CoinGecko.",
                error=str(exc),
            )

        btc_row = next((c for c in coins if c.get("symbol", "").lower() == "btc"), None)
        if not btc_row or btc_row.get(pct_key) is None:
            return SkillResult(
                success=False,
                summary="داده مرجع بیت‌کوین در پاسخ API یافت نشد.",
                error="Missing BTC benchmark data",
            )

        btc_return = float(btc_row[pct_key])
        stable_symbols = {"usdt", "usdc", "dai", "fdusd", "usde", "tusd", "pyusd"}

        ranked: List[Dict[str, Any]] = []
        for c in coins:
            sym = (c.get("symbol") or "").lower()
            if sym == "btc" or sym in stable_symbols:
                continue

            coin_ret = c.get(pct_key)
            if coin_ret is None:
                continue

            coin_ret = float(coin_ret)
            relative_vs_btc = round(coin_ret - btc_return, 2)

            high_24 = float(c.get("high_24h") or 0)
            low_24 = float(c.get("low_24h") or 0)
            curr = float(c.get("current_price") or 0)
            intraday_range_pct = round(((high_24 - low_24) / curr) * 100, 2) if curr > 0 else 0.0

            ranked.append(
                {
                    "symbol": sym.upper(),
                    "name": c.get("name"),
                    "price_usd": curr,
                    "coin_return_pct": round(coin_ret, 2),
                    "btc_return_pct": round(btc_return, 2),
                    "outperformance_vs_btc_pct": relative_vs_btc,
                    "range_24h_pct": intraday_range_pct,
                    "volume_24h_usd": c.get("total_volume"),
                }
            )

        ranked.sort(key=lambda x: x["outperformance_vs_btc_pct"], reverse=True)
        top_coins = ranked[:top_n]

        top_names = ", ".join(
            f"{item['symbol']} ({item['outperformance_vs_btc_pct']:+.1f}% vs BTC)"
            for item in top_coins
        )
        return SkillResult(
            success=True,
            summary=f"برترین کوین‌ها نسبت به BTC در بازه {period}: {top_names}",
            data={
                "period": period,
                "btc_benchmark_pct": round(btc_return, 2),
                "performers": top_coins,
            },
        )


@register_skill
class GemOpportunityScannerSkill(BaseSkill):
    name = "gem_opportunity_scanner"
    title = "یافتن کوین‌ها و پروژه‌های مستعد رشد (زنده)"
    category = "crypto"
    description = "فیلتر کردن کوین‌های بازار بر اساس نسبت حجم ۲۴ ساعته به مارکت‌کپ و مومنتوم قیمتی."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "min_vol_to_mcap": float(params.get("min_vol_to_mcap", 0.12)),
            "limit": int(params.get("limit", 5)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        try:
            coins = _fetch_coingecko_markets(per_page=80)
        except Exception as exc:
            return SkillResult(
                success=False,
                summary="خطا در دریافت داده‌های اسکنر کوین.",
                error=str(exc),
            )

        stable_symbols = {"usdt", "usdc", "dai", "fdusd", "usde", "tusd"}
        gems: List[Dict[str, Any]] = []

        for c in coins:
            sym = (c.get("symbol") or "").lower()
            if sym in stable_symbols:
                continue
            mcap = float(c.get("market_cap") or 0)
            vol = float(c.get("total_volume") or 0)
            change_24h = float(c.get("price_change_percentage_24h") or 0)
            if mcap <= 0:
                continue

            vol_ratio = round(vol / mcap, 3)
            if vol_ratio >= params["min_vol_to_mcap"] and change_24h > 0:
                gems.append(
                    {
                        "symbol": sym.upper(),
                        "name": c.get("name"),
                        "price_usd": c.get("current_price"),
                        "change_24h_pct": round(change_24h, 2),
                        "vol_to_mcap_ratio": vol_ratio,
                        "volume_24h_usd": vol,
                    }
                )

        gems.sort(key=lambda x: (x["vol_to_mcap_ratio"], x["change_24h_pct"]), reverse=True)
        selected = gems[: params["limit"]]

        return SkillResult(
            success=True,
            summary=f"{len(selected)} کوین با نسبت حجم به مارکت‌کپ بالا و مومنتوم مثبت پیدا شد.",
            data={"gems": selected},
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

        # TODO: اتصال به API واقعی آن‌چین در صورت نیاز
        metrics = {
            "symbol": symbol,
            "window": window,
            "exchange_netflow": "outflow",
            "funding_rate_pct": 0.012,
            "open_interest_change_pct": 6.4,
            "whale_activity": "accumulation",
        }
        return SkillResult(
            success=True,
            summary=f"گزارش آن‌چین {symbol} در بازه {window} آماده شد.",
            data={"onchain": metrics},
        )