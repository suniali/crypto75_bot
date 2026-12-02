# فایل جدید: bot_app/middleware.py
import time
from django.db import OperationalError, close_old_connections


class SQLiteLockRetryMiddleware:
    """جلوگیری از خطای 500 لحظه‌ای هنگام قفل بودن موقت SQLite."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        close_old_connections()
        for attempt in range(4):
            try:
                response = self.get_response(request)
                close_old_connections()
                return response
            except OperationalError as exc:
                if "database is locked" in str(exc).lower() and attempt < 3:
                    close_old_connections()
                    time.sleep(0.1 * (attempt + 1))
                    continue
                close_old_connections()
                raise