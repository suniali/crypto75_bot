from typing import Any, Dict
from .base import BaseSkill, SkillResult, register_skill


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