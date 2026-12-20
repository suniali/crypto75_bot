"""
Django Management Command: NDS Dual-Timeframe Backtest — CSV Source Edition
Save path: bot_app/management/commands/backtest_nds_csv.py
"""
import os
import re
import numpy as np
import pandas as pd
from django.core.management.base import CommandError

from nds_bot.nds_engine import Candle
from .nds_backtest_core import BaseNDSBacktestCommand


class Command(BaseNDSBacktestCommand):
    help = "اجرای بکتست دو‌تایم‌فریمی NDS از روی فایل CSV (با پشتیبانی از فرمت MT4/MT5 بدون هدر)"

    def add_arguments(self, parser):
        self.add_common_arguments(parser)
        parser.add_argument("--csv", type=str, required=True, help="مسیر فایل CSV کندل‌های 1 دقیقه‌ای")

    def load_candles(self, *args, **options) -> tuple[list[Candle], list[Candle]]:
        csv_path: str = options["csv"]
        bars_limit: int = int(options["bars"])

        if not os.path.isfile(csv_path):
            raise CommandError(f"فایل CSV یافت نشد: {csv_path}")
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", sep=None, engine="python")
        except Exception:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")

        cols_raw = [str(c).replace("\ufeff", "").strip().strip('"').strip("'") for c in df.columns]
        cols_lower = {c.lower(): orig for c, orig in zip(cols_raw, df.columns)}
        ts_col = (
            cols_lower.get("timestamp")
            or cols_lower.get("time")
            or cols_lower.get("date")
            or cols_lower.get("datetime")
            or cols_lower.get("gmt time")
            or cols_lower.get("time (utc)")
        )

        is_headerless = (
            ts_col is None
            and len(df.columns) >= 6
            and bool(re.match(r"^\d{4}[./-]\d{2}[./-]\d{2}$", cols_raw[0]))
        )

        if is_headerless:
            try:
                df = pd.read_csv(csv_path, encoding="utf-8-sig", sep=None, engine="python", header=None)
            except Exception:
                df = pd.read_csv(csv_path, encoding="utf-8-sig", header=None)
            if df.shape[1] >= 7:
                dt_idx = pd.to_datetime(
                    df[0].astype(str).str.strip() + " " + df[1].astype(str).str.strip(),
                    utc=True,
                    errors="coerce",
                )
                o_s, h_s, l_s, c_s, v_s = df[2], df[3], df[4], df[5], df[6]
            else:
                dt_idx = pd.to_datetime(df[0].astype(str).str.strip(), utc=True, errors="coerce")
                o_s, h_s, l_s, c_s = df[1], df[2], df[3], df[4]
                v_s = df[5] if df.shape[1] > 5 else 1.0
            work = pd.DataFrame({
                "dt": dt_idx,
                "open": pd.to_numeric(o_s, errors="coerce"),
                "high": pd.to_numeric(h_s, errors="coerce"),
                "low": pd.to_numeric(l_s, errors="coerce"),
                "close": pd.to_numeric(c_s, errors="coerce"),
                "volume": pd.to_numeric(v_s, errors="coerce").fillna(1.0),
            })
        else:
            if not ts_col:
                raise CommandError(f"ستون زمان در فایل CSV پیدا نشد. ستون‌های موجود: {list(df.columns)}")
            ts_series = df[ts_col]
            if np.issubdtype(ts_series.dtype, np.number):
                vals = ts_series.astype(np.int64)
                unit = "ms" if vals.abs().median() > 1e11 else "s"
                dt_idx = pd.to_datetime(vals, unit=unit, utc=True)
            elif "date" in cols_lower and "time" in cols_lower and cols_lower["date"] != cols_lower["time"]:
                dt_idx = pd.to_datetime(
                    df[cols_lower["date"]].astype(str).str.strip() + " " + df[cols_lower["time"]].astype(str).str.strip(),
                    utc=True,
                    errors="coerce",
                )
            else:
                dt_idx = pd.to_datetime(ts_series, utc=True, errors="coerce")
            vol_col = cols_lower.get("volume") or cols_lower.get("tick_volume") or cols_lower.get("real_volume")
            work = pd.DataFrame({
                "dt": dt_idx,
                "open": pd.to_numeric(df[cols_lower["open"]], errors="coerce"),
                "high": pd.to_numeric(df[cols_lower["high"]], errors="coerce"),
                "low": pd.to_numeric(df[cols_lower["low"]], errors="coerce"),
                "close": pd.to_numeric(df[cols_lower["close"]], errors="coerce"),
                "volume": pd.to_numeric(df[vol_col], errors="coerce").fillna(1.0) if vol_col else 1.0,
            })

        work = work.dropna(subset=["dt", "open", "high", "low", "close"])
        work = work.sort_values("dt").drop_duplicates(subset=["dt"], keep="last").reset_index(drop=True)
        if bars_limit and bars_limit > 0:
            work = work.iloc[-int(bars_limit):].reset_index(drop=True)

        candles_1m = [
            Candle(r.dt.to_pydatetime(), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
            for r in work.itertuples(index=False)
        ]
        candles_30m = self._resample_1m_to_30m(candles_1m)
        return candles_1m, candles_30m
