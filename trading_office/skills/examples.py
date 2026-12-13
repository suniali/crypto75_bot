from typing import Any, Dict
from .base import BaseSkill, SkillResult, register_skill


@register_skill
class BtcRelativePerformersSkill(BaseSkill):
    name = "btc_relative_performers"
    title = "بررسی رشد و نوسان نسبت به بیت‌کوین"
    category = "crypto"
    description = "پیدا کردن کوین‌ها و پروژه‌هایی که در بازه مشخص بیشترین رشد یا نوسان را نسبت به BTC داشته‌اند."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "timeframe_days": int(params.get("timeframe_days", 7)),
            "top_n": int(params.get("top_n", 5)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        days = params["timeframe_days"]
        top_n = params["top_n"]

        # TODO: اتصال به API واقعی بازار کریپتو برای محاسبه بازده و نوسان نسبی نسبت به BTC
        sample_candidates = [
            {"symbol": "SUI", "return_vs_btc_pct": 24.5, "volatility_pct": 41.2},
            {"symbol": "INJ", "return_vs_btc_pct": 18.1, "volatility_pct": 35.0},
            {"symbol": "LINK", "return_vs_btc_pct": 11.4, "volatility_pct": 22.8},
        ][:top_n]

        return SkillResult(
            success=True,
            summary=f"{len(sample_candidates)} پروژه برتر در {days} روز گذشته نسبت به BTC شناسایی شدند.",
            data={"timeframe_days": days, "performers": sample_candidates},
        )


@register_skill
class NewsAggregatorSkill(BaseSkill):
    name = "news_aggregator"
    title = "جمع‌آوری اخبار کریپتو و فارکس"
    category = "news"
    description = "دریافت و دسته‌بندی اخبار مهم بازار کریپتو و فارکس."
    requires_approval = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "market": params.get("market", "all"),  # all, crypto, forex
            "limit": int(params.get("limit", 5)),
        }

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        # TODO: اتصال به فید خبری / تقویم اقتصادی
        sample_news = [
            {"market": "forex", "headline": "گزارش تورم و نرخ بهره در کانون توجه معامله‌گران دلار", "impact": "high"},
            {"market": "crypto", "headline": "افزایش فعالیت شبکه و حجم معاملات در لایه‌های پیشرو", "impact": "medium"},
        ][: params["limit"]]

        return SkillResult(
            success=True,
            summary=f"{len(sample_news)} خبر مرتبط برای بازار '{params['market']}' جمع‌آوری شد.",
            data={"news": sample_news},
        )


@register_skill
class InstagramContentSkill(BaseSkill):
    name = "instagram_content_writer"
    title = "تولید محتوای اینستاگرام"
    category = "social"
    description = "تولید سناریو، کپشن و پیشنهاد اسلاید برای اینستاگرام بر اساس داده‌های تحلیلی یا خبری."
    requires_approval = True

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        topic = params.get("topic") or context.get("topic") or "بررسی روند بازار"
        draft = {
            "hook": f"چرا این روزها همه درباره {topic} صحبت می‌کنند؟",
            "caption": f"تحلیل کوتاه و کاربردی درباره {topic}. قبل از هر تصمیم معاملاتی، مدیریت ریسک را فراموش نکنید.",
            "hashtags": ["#کریپتو", "#فارکس", "#ترید", "#تحلیل_بازار"],
        }
        return SkillResult(
            success=True,
            summary=f"پیش‌نویس محتوای اینستاگرام برای '{topic}' آماده شد و منتظر تایید شماست.",
            data={"instagram_draft": draft},
        )


@register_skill
class TelegramPublishSkill(BaseSkill):
    name = "telegram_channel_publisher"
    title = "انتشار پیام در تلگرام"
    category = "social"
    description = "ارسال پیام تاییدشده به کانال یا گروه تلگرام."
    requires_approval = True

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        message = params.get("message") or context.get("message") or ""
        channel_id = params.get("channel_id", "@your_channel")
        if not message:
            return SkillResult(
                success=False,
                summary="متن پیام خالی است.",
                error="هیچ متنی برای ارسال به تلگرام مشخص نشده است.",
            )

        # TODO: اتصال به Telegram Bot API پس از تایید مدیر
        return SkillResult(
            success=True,
            summary=f"پیام آماده ارسال به کانال {channel_id} ثبت شد.",
            data={"channel_id": channel_id, "message_preview": message[:120]},
        )