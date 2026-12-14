from django.contrib.auth.decorators import login_required, user_passes_test
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie


@login_required(login_url="/admin/login/")
@user_passes_test(lambda user: user.is_staff, login_url="/admin/login/")
@ensure_csrf_cookie
def command_room_view(request):
    """صفحه اتاق فرمان؛ فقط کاربران staff می‌توانند آن را مدیریت کنند."""
    return render(request, "trading_office/command_room.html")
