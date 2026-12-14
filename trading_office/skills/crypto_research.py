from typing import Any, Dict, List, Optional
from .base import BaseSkill, SkillResult, register_skill
from .net_utils import http_get_json


def _fetch_coingecko_markets(vs_currency: str = "usd", per_page: int = 80) -> List[Dict[str, Any]]:
    return http_get_json(
        "https://api.coingecko.com/api/v3/coins/markets",
        params={
            "vs_currency": vs_currency,
            "order": "market_cap_desc",
            "per_page": per_page,
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "24h,7d,30d",
        },
        headers={
            "Accept": "application/json",
            "User-Agent": "JarvisTradingOffice/1.0",
        },
        timeout=12,
    )


def _parse_topic_hints(topic_raw: Any) -> Dict[str, str]:
    """استخراج مقادیر احتمالی از رشته topic در صورت ارسال خلاصه ساختاریافته."""
    hints: Dict[str, str] = {}
    text = str(topic_raw or "").strip()
    if not text:
        return hints

    for part in text.split("|"):
        seg = part.strip()
        lower = seg.lower()
        if lower.startswith("net:"):
            hints["network"] = seg.split(":", 1)[1].strip().lower()
        elif lower.startswith("sym:"):
            hints["symbol"] = seg.split(":", 1)[1].strip().upper()
        elif lower.startswith("risk:"):
            hints["risk_profile"] = seg.split(":", 1)[1].strip().lower()
        elif lower in {"24h", "7d", "30d"}:
            hints["period"] = lower

    if "symbol" not in hints and len(text) <= 12 and text.replace("-", "").replace("/", "").isalnum():
        cleaned = text.upper()
        for suffix in ("USDT", "USDC", "USD", "PERP"):
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                cleaned = cleaned[: -len(suffix)]
                break
        hints["symbol"] = cleaned

    return hints


def _normalize_crypto_params(params: Dict[str, Any]) -> Dict[str, Any]:
    hints = _parse_topic_hints(params.get("topic"))

    raw_symbol = str(params.get("symbol") or "").strip().upper()
    if raw_symbol:
        for suffix in ("USDT", "USDC", "USD", "PERP"):
            if raw_symbol.endswith(suffix) and len(raw_symbol) > len(suffix):
                raw_symbol = raw_symbol[: -len(suffix)]
                break
    if not raw_symbol and params.get("pair"):
        pair_val = str(params.get("pair")).strip().upper()
        for suffix in ("USDT", "USDC", "USD"):
            if pair_val.endswith(suffix) and len(pair_val) > len(suffix):
                pair_val = pair_val[: -len(suffix)]
                break
        raw_symbol = pair_val
    if not raw_symbol:
        raw_symbol = hints.get("symbol", "AUTO")
    if raw_symbol in {"", "ALL", "NONE", "AUTO"}:
        symbol: Optional[str] = None
    else:
        symbol = raw_symbol

    network = str(params.get("network") or hints.get("network") or "all").strip().lower()
    valid_networks = {"all", "solana", "ethereum", "base", "arbitrum", "sui", "ton", "bnb"}
    if network not in valid_networks:
        network = "all"

    risk_profile = str(params.get("risk_profile") or hints.get("risk_profile") or "balanced").strip().lower()
    if risk_profile not in {"conservative", "balanced", "high_risk"}:
        risk_profile = "balanced"

    crypto_goal = str(params.get("crypto_goal") or "").strip().lower()
    if not crypto_goal:
        crypto_goal = "gem_scan"

    return {
        "crypto_goal": crypto_goal,
        "network": network,
        "symbol": symbol,
        "risk_profile": risk_profile,
        "period_hint": hints.get("period"),
    }


@register_skill
class BtcRelativePerformersRealSkill(BaseSkill):
    name = "btc_relative_performers"
    title = "بررسی رشد و نوسان واقعی نسبت به بیت‌کوین"
    category = "crypto"
    description = "دریافت داده‌های زنده بازار و پیدا کردن کوین‌هایی که در ۲۴ ساعت، ۷ روز یا ۳۰ روز اخیر بیشترین رشد و نوسان را نسبت به BTC داشته‌اند."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        norm = _normalize_crypto_params(params)
        period = str(params.get("period") or norm["period_hint"] or "7d").lower()
        if period not in {"24h", "7d", "30d"}:
            period = "7d"
        top_n = max(1, min(int(params.get("top_n", 5)), 50))
        universe_size = max(10, min(int(params.get("universe_size", 60)), 250))
        return {
            "period": period,
            "top_n": top_n,
            "universe_size": universe_size,
            "network": norm["network"],
            "symbol": norm["symbol"],
            "risk_profile": norm["risk_profile"],
            "crypto_goal": norm["crypto_goal"],
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        period = params["period"]
        top_n = params["top_n"]
        target_symbol = params.get("symbol")
        network = params.get("network", "all")
        risk_profile = params.get("risk_profile", "balanced")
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
                    "network_filter_requested": network,
                    "network_filter_applied": False,
                    "risk_profile": risk_profile,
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

        focused_coin = None
        if target_symbol:
            focused_coin = next((item for item in ranked if item["symbol"] == target_symbol), None)
            if focused_coin and all(item["symbol"] != target_symbol for item in top_coins):
                top_coins = [focused_coin] + top_coins[: max(top_n - 1, 0)]

        top_names = ", ".join(
            f"{item['symbol']} ({item['outperformance_vs_btc_pct']:+.1f}% vs BTC)"
            for item in top_coins
        )
        focus_note = f" | تمرکز روی {target_symbol}" if target_symbol else ""
        return SkillResult(
            success=True,
            summary=(
                f"برترین کوین‌ها نسبت به BTC در بازه {period} (ریسک: {risk_profile}){focus_note}: {top_names}. "
                + (f"فیلتر شبکهٔ «{network}» درخواست شده، اما منبع فعلی آن را اعمال نمی‌کند." if network != "all" else "")
            ),
            data={
                "period": period,
                "network_filter_requested": network,
                "network_filter_applied": False,
                "risk_profile": risk_profile,
                "target_symbol": target_symbol,
                "btc_benchmark_pct": round(btc_return, 2),
                "performers": top_coins,
            },
        )


@register_skill
class GemOpportunityScannerSkill(BaseSkill):
    name = "gem_opportunity_scanner"
    title = "یافتن کوین‌ها و پروژه‌های مستعد رشد (زنده)"
    category = "crypto"
    description = "فیلتر کردن کوین‌های بازار بر اساس نسبت حجم ۲۴ ساعته به مارکت‌کپ، مومنتوم قیمتی و پروفایل ریسک."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        norm = _normalize_crypto_params(params)
        default_ratio_by_risk = {
            "conservative": 0.08,
            "balanced": 0.12,
            "high_risk": 0.20,
        }
        default_ratio = default_ratio_by_risk.get(norm["risk_profile"], 0.12)

        return {
            "min_vol_to_mcap": max(0.0, min(float(params.get("min_vol_to_mcap", default_ratio)), 5.0)),
            "limit": max(1, min(int(params.get("limit", 5)), 30)),
            "network": norm["network"],
            "symbol": norm["symbol"],
            "risk_profile": norm["risk_profile"],
            "crypto_goal": norm["crypto_goal"],
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        network = params.get("network", "all")
        target_symbol = params.get("symbol")
        risk_profile = params.get("risk_profile", "balanced")
        min_ratio = float(params["min_vol_to_mcap"])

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
        matched_symbol_row: Optional[Dict[str, Any]] = None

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
            row_data = {
                "symbol": sym.upper(),
                "name": c.get("name"),
                "network_filter_requested": network,
                "network_filter_applied": False,
                "risk_profile": risk_profile,
                "price_usd": c.get("current_price"),
                "change_24h_pct": round(change_24h, 2),
                "vol_to_mcap_ratio": vol_ratio,
                "volume_24h_usd": vol,
            }

            if target_symbol and sym.upper() == target_symbol:
                matched_symbol_row = row_data

            if vol_ratio >= min_ratio and change_24h > 0:
                gems.append(row_data)

        gems.sort(key=lambda x: (x["vol_to_mcap_ratio"], x["change_24h_pct"]), reverse=True)
        selected = gems[: params["limit"]]

        if matched_symbol_row and all(item["symbol"] != target_symbol for item in selected):
            selected = [matched_symbol_row] + selected[: max(params["limit"] - 1, 0)]

        return SkillResult(
            success=True,
            summary=(
                f"{len(selected)} کوین با نسبت حجم/مارکت‌کپ ≥ {min_ratio} "
                f"(ریسک: {risk_profile}) پیدا شد. "
                + (f"فیلتر شبکهٔ «{network}» درخواست شده، اما منبع فعلی آن را اعمال نمی‌کند." if network != "all" else "")
            ),
            data={
                "network_filter_requested": network,
                "network_filter_applied": False,
                "risk_profile": risk_profile,
                "target_symbol": target_symbol,
                "min_vol_to_mcap": min_ratio,
                "gems": selected,
            },
        )


@register_skill
class OnchainMetricsAnalyzerSkill(BaseSkill):
    name = "onchain_metrics_analyzer"
    title = "تحلیل داده‌های آن‌چین"
    category = "crypto"
    description = "بررسی جریان ورودی/خروج صرافی‌ها، فاندینگ ریت، اوپن اینترست و حرکت کیف‌پول‌ها."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        norm = _normalize_crypto_params(params)
        symbol = norm["symbol"] or "BTC"
        return {
            "symbol": symbol,
            "network": norm["network"],
            "risk_profile": norm["risk_profile"],
            "crypto_goal": norm["crypto_goal"],
            "window": str(params.get("window", "24h")).strip().lower(),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        if params["window"] not in {"1h", "4h", "24h", "7d", "30d"}:
            raise ValueError("window باید یکی از 1h، 4h، 24h، 7d یا 30d باشد.")
        symbol = params["symbol"]
        network = params["network"]
        risk_profile = params["risk_profile"]
        window = params["window"]

        # No on-chain provider is configured in this prototype. Do not emit
        # invented funding/netflow/whale values as if they were live market data.
        return SkillResult(
            success=False,
            summary=f"داده معتبر آن‌چین برای {symbol} در دسترس نیست.",
            data={
                "symbol": symbol,
                "network": network,
                "risk_profile": risk_profile,
                "window": window,
                "source": None,
                "available": False,
            },
            error="ارائه‌دهنده داده آن‌چین هنوز متصل نشده است؛ هیچ مقدار نمونه‌ای به‌عنوان داده واقعی نمایش داده نمی‌شود.",
        )
