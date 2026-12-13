from typing import Any, Dict
from .base import BaseSkill, SkillResult, register_skill


@register_skill
class WhatsAppMessengerSkill(BaseSkill):
    name = "whatsapp_messenger"
    title = "آماده‌سازی و ارسال پیام واتساپ"
    category = "social"
    description = "ساخت متن کوتاه و کاربردی برای واتساپ و ارسال پس از تایید مدیر."
    requires_approval = True

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        recipient = params.get("recipient", "default_group")
        message = (
            params.get("message")
            or context.get("message")
            or "گزارش کوتاه بازار آماده بررسی است."
        )
        # TODO: اتصال به WhatsApp Business API یا سرویس پیام‌رسان متصل به سیستم
        return SkillResult(
            success=True,
            summary=f"پیام واتساپ برای '{recipient}' آماده شد و منتظر تایید شماست.",
            data={"recipient": recipient, "message": message},
        )


@register_skill
class VisualCardBriefGeneratorSkill(BaseSkill):
    name = "visual_card_brief_generator"
    title = "تولید سناریو و متن کارت تصویری / پست"
    category = "social"
    description = "تهیه تیتر، نکات کلیدی و راهنمای بصری برای طراحی پست یا استوری."
    requires_approval = False

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        title = params.get("title") or context.get("topic") or "خلاصه وضعیت بازار"
        bullets = params.get("bullets") or [
            "بررسی رفتار قیمت نسبت به سطوح کلیدی",
            "رصد اخبار و تقویم اقتصادی روز",
            "کنترل ریسک قبل از تصمیم‌گیری",
        ]
        brief = {
            "headline": title,
            "bullet_points": bullets[:4],
            "layout_hint": "تیتر پررنگ در بالا، ۳ نکته کوتاه در وسط، فراخوان اقدام در پایین",
        }
        return SkillResult(
            success=True,
            summary=f"طرح متن کارت تصویری برای '{title}' آماده شد.",
            data={"visual_brief": brief},
        )