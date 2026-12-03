from django.urls import path
from django.contrib.auth import views as auth_views
from .views import (
    journal_dashboard,
    update_trade_note_api,
    py_backup_view,
    list_backups_view,
    restore_backup_view,
    day_trades_api_view,
    api_get_ai_analysis,
    api_check_new_signals,
    api_latest_signal,
    api_live_telemetry,
    api_close_all_virtual_trades
)

urlpatterns = [
    path('accounts/login/', auth_views.LoginView.as_view(
            template_name='registration/login.html',
            redirect_authenticated_user=True),
        name='login'),
    path('accounts/logout/', auth_views.LogoutView.as_view(next_page='login'), name='logout'),
    path('', journal_dashboard, name='dashboard'),
    path('api/journal/update-note',update_trade_note_api, name='update_trade_note'),
    path('api/take-backup/', py_backup_view, name='take_backup'),
    path('api/list-backups/', list_backups_view, name='list_backups'),
    path('api/restore-backup/', restore_backup_view, name='restore_backup'),
    path('api/day-trades/', day_trades_api_view, name='day_trades_api'),
    path('api/ai-analysis/', api_get_ai_analysis, name='api_ai_analysis'),
    path('api/check-signals/', api_check_new_signals, name='api_check_signals'),
    path('api/latest-signal/', api_latest_signal, name='api_latest_signal'),
    path('api/live/telemetry/', api_live_telemetry, name='api_live_telemetry'),
    path('api/virtual-trades/close-all/', api_close_all_virtual_trades, name='api_close_all_virtual_trades'),
]