"""
Django Management Command: NDS Dual-Timeframe Backtest — MetaTrader 5 Live/Terminal Edition
Save path: bot_app/management/commands/backtest_nds_mt5.py
"""
from datetime import datetime, timezone
from django.core.management.base import CommandError

from nds_bot.nds_engine import Candle
from .nds_backtest_core import BaseNDSBacktestCommand


class Command(BaseNDSBacktestCommand):
    help = "اجرای بکتست دو‌تایم‌فریمی NDS مستقیماً از ترمینال MetaTrader 5"

    def add_arguments(self, parser):
        self.add_common_arguments(parser)
        parser.add_argument("--mt5-path", type=str, default=None, help="مسیر فایل terminal64.exe (اختیاری)")
        parser.add_argument("--mt5-bars", type=int, default=50000, help="تعداد کندل M1 دریافتی از MT5")
        parser.add_argument("--mt5-server", type=str, default=None, help="سرور MT5 (اختیاری)")
        parser.add_argument("--mt5-login", type=int, default=None, help="شماره حساب MT5 (اختیاری)")
        parser.add_argument("--mt5-password", type=str, default=None, help="رمز حساب MT5 (اختیاری)")

    def load_candles(self, *args, **options) -> tuple[list[Candle], list[Candle]]:
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise CommandError("پکیج MetaTrader5 نصب نیست. ابتدا `pip install MetaTrader5` را اجرا کنید.") from exc

        symbol: str = options["symbol"]
        bars_limit: int = int(options["bars"])
        mt5_bars: int = bars_limit if bars_limit > 0 else int(options["mt5_bars"])

        init_kwargs = {}
        if options.get("mt5_path"):
            init_kwargs["path"] = options["mt5_path"]
        if options.get("mt5_server"):
            init_kwargs["server"] = options["mt5_server"]
        if options.get("mt5_login"):
            init_kwargs["login"] = int(options["mt5_login"])
        if options.get("mt5_password"):
            init_kwargs["password"] = options["mt5_password"]

        if not mt5.initialize(**init_kwargs):
            raise CommandError(f"اتصال به MetaTrader 5 ناموفق بود: {mt5.last_error()}")

        try:
            if not mt5.symbol_select(symbol, True):
                raise CommandError(f"نماد {symbol} در Market Watch فعال نشد.")

            rates_1m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, mt5_bars)
            if rates_1m is None or len(rates_1m) == 0:
                raise CommandError(f"دریافت کندل‌های M1 از MT5 ناموفق بود: {mt5.last_error()}")

            candles_1m = [
                Candle(
                    datetime.fromtimestamp(int(r["time"]), tz=timezone.utc),
                    float(r["open"]),
                    float(r["high"]),
                    float(r["low"]),
                    float(r["close"]),
                    float(r["tick_volume"]),
                )
                for r in rates_1m
            ]

            rates_30m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M30, 0, max(100, mt5_bars // 20))
            if rates_30m is not None and len(rates_30m) > 0:
                candles_30m = [
                    Candle(
                        datetime.fromtimestamp(int(r["time"]), tz=timezone.utc),
                        float(r["open"]),
                        float(r["high"]),
                        float(r["low"]),
                        float(r["close"]),
                        float(r["tick_volume"]),
                    )
                    for r in rates_30m
                ]
            else:
                candles_30m = self._resample_1m_to_30m(candles_1m)

            return candles_1m, candles_30m
        finally:
            mt5.shutdown()
