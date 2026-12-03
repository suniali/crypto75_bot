from django.contrib import admin
from decouple import config

from bot_app.models import (
    UserAlert,
    Watchlist,
    TelegramUser,
    TradeJournal,
    MarketCandle,
    TradeDecisionLog,
    BotProfile,
    VirtualTrade
    )

CURENCY_UNIT=config("CURENCY_UNIT", default="$")


@admin.register(TelegramUser)
class TelegramUserAdmin(admin.ModelAdmin):
    list_display = ('id','chat_id','username','first_name','is_blocked','created_at')
    list_filter = ('is_blocked', 'created_at')
    search_fields = ('chat_id', 'username', 'first_name')

@admin.register(UserAlert)
class UserAlertAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'symbol', 'target_price', 'is_active', 'created_at')
    list_filter = ('is_active', 'market_type', 'created_at')
    search_fields = ('user__chat_id', 'user__username', 'symbol')
    autocomplete_fields = ('user',)

@admin.register(Watchlist)
class WatchlistAdmin(admin.ModelAdmin):
    list_display = ('id','user','symbol','time_frame','market_type','created_at')
    list_filter = ('time_frame','market_type','created_at')
    search_fields = ('user__chat_id','symbol','time_frame')


@admin.action(description='✅ فعال‌سازی معاملات انتخاب‌شده (شامل شدن در آمار)')
def make_active(modeladmin, request, queryset):
    queryset.update(is_active=True)


@admin.action(description='❌ غیرفعال‌سازی معاملات انتخاب‌شده (حذف از آمار و گزارش‌ها)')
def make_inactive(modeladmin, request, queryset):
    queryset.update(is_active=False)


@admin.register(TradeJournal)
class TradeJournalAdmin(admin.ModelAdmin):
    # ستون‌های نمایشی در جدول ادمین
    list_display = [
        'id', 'user', 'symbol','position_id', 'trade_type', 'volume',
        'entry_price', 'exit_price', 'net_profit_display',
        'result', 'is_active', 'entry_time'
    ]

    # فیلترهای سمت راست پنل
    list_filter = ['is_active', 'result', 'trade_type', 'symbol', 'created_at']

    # قابلیت جستجو
    search_fields = ['symbol','position_id', 'user__username', 'user__telegram_id', 'notes']

    # ویرایش سریع مستقیم از روی جدول (بدون باز کردن صفحه)
    list_editable = ['is_active', 'result']

    # اکشن‌های گروهی برای ادمین
    actions = [make_active, make_inactive]

    # تعداد آیتم در هر صفحه
    list_per_page = 25

    # نمایش زیباتر سود خالص در ادمین
    @admin.display(description=f'سود خالص ({CURENCY_UNIT})')
    def net_profit_display(self, obj):
        val = obj.net_profit
        color = 'green' if val >= 0 else 'red'
        return f"{CURENCY_UNIT}{val:,.2f}"


@admin.register(MarketCandle)
class MarketCandleAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'symbol',
        'timeframe',
        'open_time',
        'open_price',
        'high_price',
        'low_price',
        'close_price',
        'volume',  
    )

@admin.register(TradeDecisionLog)
class TradeDecisionLogAdmin(admin.ModelAdmin):
    list_display=(
        'symbol',
        'timestamp',
        'action',
        'ai_confidence',
        'features_snapshot',
        'result_status',
        'net_profit',
    )

@admin.register(BotProfile)
class BotProfileAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'name',
        'initial_balance', 
        'balance',
        'realized_pnl',
        'peak_balance',
        'current_drawdown_pct',
        'max_drawdown_pct',
        'point_value_per_lot',
        'is_active',
        'updated_at',
        
        )

@admin.register(VirtualTrade)
class VirtualTradeAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'profile',
        'decision_log', 
        'symbol', 
        'timeframe', 
        'side', 
        'entry_price', 
        'stop_loss',
        'tp1_price',
        'take_profit',
        'initial_volume',
        'remaining_volume',
        'tp1_hit',
        'realized_pnl',
        'status',
        'opened_at',
        'closed_at',
        )