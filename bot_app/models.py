from django.db import models
from decimal import Decimal

from decouple import config


CURENCY_UNIT=config("CURENCY_UNIT", default="$")

class MarketType(models.TextChoices):
    CRYPTO = 'CRYPTO', 'کریپتوکارنسی'
    FOREX = 'FOREX', 'فارکس'


# ==========================================
# 1. مدل کاربر تلگرام (TelegramUser)
# ==========================================
class TelegramUser(models.Model):
    chat_id = models.BigIntegerField(unique=True, db_index=True, verbose_name="آیدی چت تلگرام")
    username = models.CharField(max_length=100, null=True, blank=True, verbose_name="نام کاربری")
    first_name = models.CharField(max_length=100, null=True, blank=True, verbose_name="نام")
    initial_balance = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal('100.00'), verbose_name="موجودی اولیه")
    currency = models.CharField(max_length=10, default="USD", verbose_name="ارز پایه")
    is_blocked = models.BooleanField(default=False, verbose_name="بلاک شده")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="تاریخ عضویت")

    class Meta:
        verbose_name = "کاربر تلگرام"
        verbose_name_plural = "کاربران تلگرام"
        ordering = ['-created_at']

    def __str__(self):
        username_display =f'{self.username}' if self.username else str(self.chat_id)
        return f"@{username_display} - {CURENCY_UNIT}{self.initial_balance}" 

# ==========================================
# 3. مدل هشدارهای قیمت (UserAlert)
# ==========================================
class AlertCondition(models.TextChoices):
    ABOVE = 'ABOVE', 'عبور رو به بالا'
    BELOW = 'BELOW', 'عبور رو به پایین'

class UserAlert(models.Model):
    user = models.ForeignKey(TelegramUser, on_delete=models.CASCADE, related_name='alerts', verbose_name="کاربر")
    symbol = models.CharField(max_length=20, verbose_name="نماد معاملاتی")
    target_price = models.DecimalField(max_digits=20, decimal_places=8, verbose_name="قیمت هدف")
    market_type = models.CharField(max_length=10, choices=MarketType.choices, default=MarketType.CRYPTO,
                                   verbose_name="نوع مارکت")
    condition = models.CharField(max_length=5, choices=AlertCondition.choices,
                                 blank=True, default='', verbose_name="جهت هشدار")
    created_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True,
                                        verbose_name="قیمت هنگام ثبت")
    is_active = models.BooleanField(default=True, verbose_name="فعال")
    is_triggered = models.BooleanField(default=False, verbose_name="فعال‌شده / هشدار داده‌شده")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="تاریخ ثبت")

    class Meta:
        verbose_name = "هشدار قیمت"
        verbose_name_plural = "هشدارهای قیمت"
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', 'is_active']),
            models.Index(fields=['symbol', 'is_active']),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['user', 'symbol', 'target_price', 'market_type'],
                condition=models.Q(is_active=True),
                name='unique_active_alert'
            )
        ]

    @property
    def is_forex(self) -> bool:
        return self.market_type == MarketType.FOREX

    def __str__(self):
        return f"{self.user} | {self.symbol} -> {self.target_price:.4f}"


# ==========================================
# 4. مدل دیده‌بان نمادها (Watchlist)
# ==========================================
class Watchlist(models.Model):
    user = models.ForeignKey(TelegramUser, on_delete=models.CASCADE, related_name='watchlists', verbose_name="کاربر")
    symbol = models.CharField(max_length=20, verbose_name="نماد معاملاتی")
    time_frame = models.CharField(max_length=10, default='1h', verbose_name="تایم فریم")
    market_type = models.CharField(max_length=10, choices=MarketType.choices, default=MarketType.CRYPTO,
                                   verbose_name="نوع مارکت")
    is_active = models.BooleanField(default=True, verbose_name="فعال")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="تاریخ ثبت")

    class Meta:
        verbose_name = "دیده‌بان"
        verbose_name_plural = "دیده‌بان‌ها"
        ordering = ['-created_at']
        unique_together = ('user', 'symbol', 'time_frame', 'market_type')

    def __str__(self):
        return f"{self.user} | {self.symbol} ({self.time_frame})"


# ==========================================
# 5. مدل ژورنال معاملات (TradeJournal)
# ==========================================
class ActiveTradeManager(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(is_active=True)


class TradeJournal(models.Model):
    TRADE_TYPES = [('BUY', 'Buy'), ('SELL', 'Sell')]
    RESULT_CHOICES = [
        ('WIN', 'Win'),
        ('LOSS', 'Loss'),
        ('BE', 'Break Even'),
        ('PENDING', 'Pending'),
    ]

    user = models.ForeignKey(TelegramUser, on_delete=models.CASCADE, related_name='trades', verbose_name="کاربر")
    position_id = models.BigIntegerField(null=True, blank=True, unique=True,verbose_name="شناسه پوزیشن")
    symbol = models.CharField(max_length=20, verbose_name="نماد معاملاتی")
    market_type = models.CharField(max_length=10, choices=MarketType.choices, default=MarketType.CRYPTO,
                                   verbose_name="نوع مارکت")
    trade_type = models.CharField(max_length=4, choices=TRADE_TYPES, verbose_name="نوع پوزیشن")

    # حجمی و قیمتی
    volume = models.DecimalField(max_digits=12, decimal_places=4, default=Decimal('0.01'),
                                 verbose_name="حجم (لات/تعداد)")
    entry_price = models.DecimalField(max_digits=20, decimal_places=8, verbose_name="قیمت ورود")
    exit_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True, verbose_name="قیمت خروج")
    stop_loss = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True, verbose_name="حد ضرر (SL)")
    take_profit = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True,
                                      verbose_name="حد سود (TP)")

    # سود و هزینه‌ها
    profit = models.DecimalField(max_digits=15, decimal_places=2, default=Decimal('0.00'),
                                 verbose_name=f"سود/زیان خام ({CURENCY_UNIT})")
    commission = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal('0.00'),
                                     verbose_name=f"کمیسیون ({CURENCY_UNIT})")
    swap = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal('0.00'), verbose_name=f"سوآپ ({CURENCY_UNIT})")

    result = models.CharField(max_length=10, choices=RESULT_CHOICES, default='PENDING', verbose_name="نتیجه")
    notes = models.TextField(null=True, blank=True, verbose_name="توضیحات/استراتژی")
    image = models.ImageField(upload_to='trade_charts/%Y/%m/', null=True, blank=True, verbose_name="تصویر چارت")

    # کنترل ادمین
    is_active = models.BooleanField(default=True, verbose_name="فعال / شامل در محاسبات")

    # زمان‌بندی
    entry_time = models.DateTimeField(null=True, blank=True, verbose_name="زمان ورود")
    exit_time = models.DateTimeField(null=True, blank=True, verbose_name="زمان خروج")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="تاریخ ثبت سیستم")

    objects = models.Manager()
    active_objects = ActiveTradeManager()

    class Meta:
        verbose_name = "ژورنال معامله"
        verbose_name_plural = "ژورنال‌های معاملاتی"
        ordering = ['-entry_time', '-created_at']
        indexes = [
            models.Index(fields=["user", "is_active", "entry_time"]),
            models.Index(fields=["symbol"]),
            models.Index(fields=["result"]),
        ]

    @property
    def net_profit(self) -> Decimal:
        """محاسبه سود/زیان خالص نهایی با خروجی دقیق Decimal"""
        p = self.profit or Decimal('0.00')

        # اگر کمیسیون مثبت ذخیره شده، آن را منفی (منهای سود) می‌کنیم
        c = self.commission or Decimal('0.00')
        if c > 0:
            c = -c

        s = self.swap or Decimal('0.00')

        # سود ناخالص + کمیسیون (منفی) + سوآپ
        return round(p + c + s, 2)

    @property
    def planned_risk_reward(self) -> float:
        """ریسک به ریوارد برنامه‌ریزی‌شده"""
        if self.stop_loss and self.take_profit and self.entry_price:
            risk = abs(self.entry_price - self.stop_loss)
            reward = abs(self.take_profit - self.entry_price)
            if risk > 0:
                return round(float(reward / risk), 2)
        return 0.0

    @property
    def realized_risk_reward(self) -> float:
        """ریسک به ریوارد واقعی محقق‌شده (فقط برای معاملات WIN)"""
        if self.result != 'WIN':
            return 0.0

        if self.stop_loss and self.exit_price and self.entry_price:
            risk = abs(self.entry_price - self.stop_loss)
            realized_reward = (
                self.exit_price - self.entry_price
                if self.trade_type == 'BUY'
                else self.entry_price - self.exit_price
            )
            if risk > 0:
                return round(float(realized_reward / risk), 2)
        return 0.0

    def to_dict(self) -> dict:
        """تبدیل به دیکشنری برای توابع چارت و Gemini"""
        return {
            'id': self.id,
            'symbol': self.symbol,
            'trade_type': self.trade_type,
            'profit': float(self.profit),
            'commission': float(self.commission),
            'swap': float(self.swap),
            'net_profit': self.net_profit,
            'result': self.result,
            'is_active': self.is_active,
            'time': self.entry_time.isoformat() if self.entry_time else self.created_at.isoformat(),
            'rr': self.realized_risk_reward or self.planned_risk_reward
        }

    def __str__(self):
        return f"{self.user} | {self.symbol} ({self.trade_type}) | PnL: {CURENCY_UNIT}{self.net_profit:,.2f}"

class MarketCandle(models.Model):
    """مدل برای ذخیره کندل‌های بازار (جهت تحلیل و استخراج ویژگی‌ها)"""

    symbol = models.CharField(max_length=20, db_index=True,verbose_name="نماد")  # مثل EURUSD یا BTCUSDT
    timeframe = models.CharField(max_length=10, verbose_name="تایم فریم")  # مثل 1h, 15m, 4h
    open_time = models.DateTimeField(db_index=True, verbose_name="زمان باز شدن کندل")
    open_price = models.DecimalField(max_digits=12, decimal_places=5, verbose_name="قیمت باز شدن")
    high_price = models.DecimalField(max_digits=12, decimal_places=5, verbose_name="بالاترین قیمت")
    low_price = models.DecimalField(max_digits=12, decimal_places=5, verbose_name="پایین‌ترین قیمت")
    close_price = models.DecimalField(max_digits=12, decimal_places=5, verbose_name="قیمت بسته شدن")
    volume = models.DecimalField(max_digits=20, decimal_places=2, verbose_name="حجم")

    class Meta:
        unique_together = ('symbol', 'timeframe', 'open_time')
        ordering = ['-open_time']

    def __str__(self):
        return (
            f'{self.symbol} [{self.timeframe}] - {self.open_time.strftime("%Y-%m-%d %H:%M")}'
        )


class TradeDecisionLog(models.Model):
    """مدل برای ثبت تصمیمات لایه هوش مصنوعی و نتیجه نهایی آن‌ها"""

    ACTION_CHOICES = [
        ('BUY', 'Buy'),
        ('SELL', 'Sell'),
        ('HOLD', 'Hold / Neutral'),
    ]
    NOTIFICATION_STATUS_CHOICES = [
        ('none', 'None'),
        ('pending', 'Pending'),
        ('sent', 'Sent'),
        ('failed', 'Failed'),
    ]
    symbol = models.CharField(max_length=20,verbose_name="نماد معاملاتی")
    timestamp = models.DateTimeField(auto_now_add=True, verbose_name="زمان تصمیم‌گیری")
    action = models.CharField(max_length=10, choices=ACTION_CHOICES, verbose_name='اقدام')
    ai_confidence = models.FloatField(
        verbose_name='درصد اطمینان مدل',
        help_text='درصد اطمینان مدل هوش مصنوعی (بین 0 تا 1)'
    )

    # مقادیر ویژگی‌ها در لحظه تصمیم‌گیری (به صورت JSON برای انعطاف‌پذیری)
    features_snapshot = models.JSONField(
        default=dict, help_text='مقادیر RSI, ATR, فاصله تا اردر بلاک و غیره',verbose_name="ویژگی‌ها در لحظه تصمیم‌گیری"
    )

    # نتیجه معامله‌ای که بر اساس این تصمیم انجام شده
    result_status = models.CharField(
        max_length=10, blank=True, null=True,verbose_name="نتیجه معامله",
    )  # WIN, LOSS, BE
    net_profit = models.DecimalField(
        max_digits=10, decimal_places=2, blank=True, null=True, verbose_name="سود خالص"
    )
    notification_status = models.CharField(
        max_length=20, choices=NOTIFICATION_STATUS_CHOICES, default='none', db_index=True
    )
    notification_attempts = models.PositiveIntegerField(default=0)
    notification_sent_at = models.DateTimeField(null=True, blank=True)
    telegram_message_id = models.BigIntegerField(null=True, blank=True)
    last_notification_error = models.TextField(null=True, blank=True)

    def __str__(self):
        return f'{self.symbol} -> {self.action} (Confidence: {self.ai_confidence:.2f}) at {self.timestamp}'


class BotProfile(models.Model):
    """پروفایل مجازی ربات برای شبیه‌سازی معاملات بدون ارسال سفارش به متاتریدر."""
    name = models.CharField(max_length=100, unique=True, default="NDS_SUPER_SCALP_BOT", verbose_name="نام پروفایل ربات")
    initial_balance = models.DecimalField(max_digits=14, decimal_places=2, default=Decimal("100.00"), verbose_name="موجودی اولیه")
    balance = models.DecimalField(max_digits=14, decimal_places=2, default=Decimal("100.00"), verbose_name="موجودی فعلی")
    realized_pnl = models.DecimalField(max_digits=14, decimal_places=2, default=Decimal("0.00"), verbose_name="سود/زیان تحقق‌یافته")
    peak_balance = models.DecimalField(max_digits=14, decimal_places=2, default=Decimal("100.00"), verbose_name="بیشترین موجودی")
    current_drawdown_pct = models.FloatField(default=0.0, verbose_name="دراودان فعلی")
    max_drawdown_pct = models.FloatField(default=0.10, verbose_name="حداکثر دراودان مجاز")
    point_value_per_lot = models.DecimalField(max_digits=12, decimal_places=4, default=Decimal("1.0000"), verbose_name="ارزش هر واحد قیمت به ازای ۱ لات")
    is_active = models.BooleanField(default=True, verbose_name="فعال")
    updated_at = models.DateTimeField(auto_now=True, verbose_name="آخرین بروزرسانی")

    class Meta:
        verbose_name = "پروفایل مجازی ربات"
        verbose_name_plural = "پروفایل‌های مجازی ربات"

    def __str__(self):
        return f"{self.name} | Balance: {CURENCY_UNIT}{self.balance:,.2f} | PnL: {CURENCY_UNIT}{self.realized_pnl:+,.2f}"


class VirtualTrade(models.Model):
    """معامله مجازی باز/بسته‌شده توسط ربات بدون ارتباط با متاتریدر."""
    SIDE_CHOICES = [("BUY", "Buy"), ("SELL", "Sell")]
    STATUS_CHOICES = [
        ("OPEN", "Open"),
        ("PARTIAL_TP1", "Partial TP1 (BE)"),
        ("TP_HIT", "TP Hit"),
        ("SL_HIT", "SL Hit"),
        ("BE_HIT", "Break Even Hit"),
    ]

    profile = models.ForeignKey(BotProfile, on_delete=models.CASCADE, related_name="virtual_trades", verbose_name="پروفایل ربات")
    decision_log = models.ForeignKey(
        TradeDecisionLog,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="virtual_trades",
        verbose_name="لاگ سیگنال",
    )
    symbol = models.CharField(max_length=20, db_index=True, verbose_name="نماد")
    timeframe = models.CharField(max_length=10, default="M1", verbose_name="تایم فریم")
    side = models.CharField(max_length=4, choices=SIDE_CHOICES, verbose_name="جهت")

    entry_price = models.DecimalField(max_digits=20, decimal_places=8, verbose_name="قیمت ورود")
    stop_loss = models.DecimalField(max_digits=20, decimal_places=8, verbose_name="حد ضرر فعلی")
    tp1_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True, verbose_name="تارگت اول (TP1)")
    take_profit = models.DecimalField(max_digits=20, decimal_places=8, verbose_name="تارگت نهایی")

    initial_volume = models.DecimalField(max_digits=12, decimal_places=4, verbose_name="حجم اولیه")
    remaining_volume = models.DecimalField(max_digits=12, decimal_places=4, verbose_name="حجم باقیمانده")
    tp1_hit = models.BooleanField(default=False, verbose_name="رسیدن به TP1 و بریک‌ایون")

    realized_pnl = models.DecimalField(max_digits=14, decimal_places=2, default=Decimal("0.00"), verbose_name="سود/زیان تحقق‌یافته")
    status = models.CharField(max_length=15, choices=STATUS_CHOICES, default="OPEN", db_index=True, verbose_name="وضعیت")

    opened_at = models.DateTimeField(auto_now_add=True, verbose_name="زمان ورود مجازی")
    closed_at = models.DateTimeField(null=True, blank=True, verbose_name="زمان بسته شدن")

    class Meta:
        verbose_name = "معامله مجازی ربات"
        verbose_name_plural = "معاملات مجازی ربات"
        ordering = ["-opened_at"]

    def __str__(self):
        return f"#{self.id} {self.symbol} {self.side} [{self.status}] rem={self.remaining_volume}"