from django.core.management.base import BaseCommand
from trading_office.engine import office_engine
from trading_office.models import Agent, Desk, SkillDefinition, WorkItem


class Command(BaseCommand):
    help = "تست اسکلت اتاق فرمان، ایجنت‌ها، ارجاع و تایید مدیر"

    def handle(self, *args, **options):
        manager_desk, _ = Desk.objects.get_or_create(
            name="میز مدیریت",
            defaults={"desk_type": Desk.DeskType.MANAGER, "pos_x": 0, "pos_y": 0},
        )
        crypto_desk, _ = Desk.objects.get_or_create(
            name="میز تحلیل کریپتو",
            defaults={"desk_type": Desk.DeskType.EMPLOYEE, "pos_x": 2, "pos_y": 1},
        )
        social_desk, _ = Desk.objects.get_or_create(
            name="میز محتوا و شبکه‌های اجتماعی",
            defaults={"desk_type": Desk.DeskType.EMPLOYEE, "pos_x": 4, "pos_y": 1},
        )

        s_btc, _ = SkillDefinition.objects.get_or_create(
            code_name="btc_relative_performers",
            defaults={"title": "رشد نسبی نسبت به BTC", "category": "crypto"},
        )
        s_ig, _ = SkillDefinition.objects.get_or_create(
            code_name="instagram_content_writer",
            defaults={
                "title": "تولید محتوای اینستاگرام",
                "category": "social",
                "requires_approval": True,
            },
        )

        analyst, _ = Agent.objects.get_or_create(
            name="آرش",
            defaults={"role_title": "تحلیلگر کریپتو", "desk": crypto_desk},
        )
        analyst.skills.add(s_btc)

        creator, _ = Agent.objects.get_or_create(
            name="سارا",
            defaults={"role_title": "مسئول محتوا و شبکه‌های اجتماعی", "desk": social_desk},
        )
        creator.skills.add(s_ig)

        work = WorkItem.objects.create(
            title="بررسی کوین‌های برتر ۷ روز اخیر و آماده‌سازی محتوای اینستاگرام",
            current_agent=analyst,
            payload={"topic": "برترین کوین‌ها نسبت به بیت‌کوین در ۷ روز گذشته"},
        )

        # ۱. اجرای مهارت اول توسط تحلیلگر
        office_engine.execute_skill(
            work_item=work,
            agent=analyst,
            skill_code_name="btc_relative_performers",
            params={"timeframe_days": 7, "top_n": 3},
        )

        # ۲. ارجاع کار به ایجنت محتوا
        office_engine.handoff_work(
            work_item=work,
            from_agent=analyst,
            to_agent=creator,
            note="لیست کوین‌های برتر برای تولید محتوا به سارا ارجاع شد.",
        )

        # ۳. اجرای مهارت تولید محتوا (که requires_approval=True دارد و به میز مدیر می‌رود)
        office_engine.execute_skill(
            work_item=work,
            agent=creator,
            skill_code_name="instagram_content_writer",
        )

        work.refresh_from_db()
        self.stdout.write(self.style.SUCCESS(f"وضعیت فعلی کار: {work.get_state_display()}"))
        for log in work.output_log:
            self.stdout.write(f" - [{log['event']}] {log['message']}")