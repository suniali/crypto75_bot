from django.shortcuts import render


def command_room_view(request):
    """صفحه اصلی داشبورد گیمیفیکیشن اتاق فرمان."""
    return render(request, "trading_office/command_room.html")