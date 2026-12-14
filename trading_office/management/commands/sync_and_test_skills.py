from django.core.management.base import BaseCommand
from trading_office.models import SkillDefinition
from trading_office.skills import skill_registry


class Command(BaseCommand):
    help = "همگام‌سازی مهارت‌های SkillRegistry با مدل SkillDefinition و اجرای تست مهارت‌های جدید"

    def add_arguments(self, parser):
        parser.add_argument(
            "--no-test",
            action="store_true",
            help="فقط همگام‌سازی را انجام می‌دهد و تست مهارت‌ها را اجرا نمی‌کند.",
        )

    def handle(self, *args, **options):
        created_count = 0
        updated_count = 0

        registered_skills = skill_registry.list_skills()
        if not registered_skills:
            self.stdout.write(
                self.style.WARNING("هیچ مهارتی در skill_registry پیدا نشد. ایمپورت مهارت‌ها را بررسی کنید.")
            )
            return

        for skill in registered_skills:
            obj, created = SkillDefinition.objects.update_or_create(
                code_name=skill.name,
                defaults={
                    "title": skill.title or skill.name,
                    "category": skill.category or "general",
                    "description": skill.description or "",
                    "requires_approval": bool(skill.requires_approval),
                    # Do not silently re-enable a skill that an administrator disabled.
                },
            )
            if created:
                created_count += 1
            else:
                updated_count += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"همگام‌سازی انجام شد: {created_count} مهارت جدید ساخته شد، {updated_count} مهارت به‌روزرسانی شد (کل: {SkillDefinition.objects.count()})."
            )
        )

        if options["no_test"]:
            return

        self._run_skill_tests()

    def _run_skill_tests(self):
        self.stdout.write(self.style.MIGRATE_HEADING("\n--- شروع تست مهارت‌ها ---"))
        context = {"symbol": "RENDER", "topic": "بررسی کوین‌های مستعد رشد و تقویم اقتصادی"}

        test_cases = [
            ("gem_opportunity_scanner", {"sector": "ai", "min_liquidity_usd": 1_000_000, "limit": 3}),
            ("onchain_metrics_analyzer", {"symbol": "BTC", "window": "24h"}),
            ("economic_calendar_monitor", {"currency": "USD", "only_high_impact": True}),
            ("visual_card_brief_generator", {"title": "رصد ترند هوش مصنوعی و آن‌چین"}),
            ("whatsapp_messenger", {"recipient": "گروه_ترید", "message": "گزارش اولیه آماده تایید مدیر است."}),
            ("position_size_calculator", {"balance": 2000.0, "risk_pct": 1.0, "stop_distance": 50.0}),
            ("trade_journal_recorder", {"note": "تست موفقیت‌آمیز اجرای مهارت‌ها در اسکلت اتاق فرمان."}),
        ]

        for skill_name, params in test_cases:
            try:
                skill = skill_registry.get(skill_name)
                result = skill.run(context=context, params=params)
                if result.success:
                    context[skill_name] = result.data
                    approval_tag = " [نیاز به تایید مدیر]" if skill.requires_approval else ""
                    self.stdout.write(
                        self.style.SUCCESS(f"✔ {skill_name}{approval_tag}: {result.summary}")
                    )
                elif isinstance(result.data, dict) and result.data.get("available") is False:
                    self.stdout.write(
                        self.style.WARNING(f"! {skill_name} متصل نیست (بدون داده ساختگی): {result.error or result.summary}")
                    )
                else:
                    self.stdout.write(
                        self.style.ERROR(f"✘ {skill_name} ناموفق: {result.error or result.summary}")
                    )
            except KeyError as exc:
                self.stdout.write(self.style.WARNING(f"! مهارت '{skill_name}' ثبت نشده است: {exc}"))
            except Exception as exc:
                self.stdout.write(self.style.ERROR(f"✘ خطای غیرمنتظره در {skill_name}: {exc}"))