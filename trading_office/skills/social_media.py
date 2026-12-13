from typing import Any, Dict, List
from .base import BaseSkill, SkillResult, register_skill


@register_skill
class WhatsAppMessengerSkill(BaseSkill):
    name = "whatsapp_messenger"
    title = "آماده‌سازی و ارسال پیام واتساپ"
    category = "social"
    description = "ساخت متن کوتاه و کاربردی برای واتساپ و ارسال پس از تایید مدیر."
    requires_approval = True

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        ctx = context if isinstance(context, dict) else {}
        recipient = str(params.get("recipient") or ctx.get("recipient") or "default_group")
        topic = params.get("topic") or ctx.get("topic") or ""

        default_msg = (
            f"گزارش کوتاه بازار درباره {topic} آماده بررسی است."
            if topic
            else "گزارش کوتاه بازار آماده بررسی است."
        )
        message = str(params.get("message") or ctx.get("message") or default_msg)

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
        ctx = context if isinstance(context, dict) else {}
        title = str(
            params.get("title")
            or params.get("topic")
            or ctx.get("topic")
            or "خلاصه وضعیت بازار"
        )

        raw_bullets = params.get("bullets")
        if isinstance(raw_bullets, list) and raw_bullets:
            bullets: List[str] = [str(b) for b in raw_bullets if str(b).strip()]
        elif isinstance(raw_bullets, str) and raw_bullets.strip():
            bullets = [line.strip() for line in raw_bullets.splitlines() if line.strip()]
        else:
            bullets = [
                f"بررسی رفتار قیمت {title} نسبت به سطوح کلیدی",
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