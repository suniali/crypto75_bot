# بکتست از روی CSV
python -u manage.py backtest_nds_csv 
  --symbol XAUUSD 
  --csv data/DAT_MT_XAUUSD_M1_2025.csv 
  --spread-points 0.20 --slippage-points 0.05 --commission-per-lot 7.0 
  --oos-ratio 0.30 --wf-folds 4 --train-meta-model 
  --output backtest_reports/nds_csv_report.html

# بکتست مستقیم از MetaTrader 5
python -u manage.py backtest_nds_mt5 
  --symbol XAUUSD 
  --mt5-bars 50000 
  --spread-points 0.20 --slippage-points 0.05 --commission-per-lot 7.0 
  --output backtest_reports/nds_mt5_report.html


  # ۱. ساخت سشن و نصب پکیج‌ها
colab new -s nds
colab install -s nds numpy pandas scikit-learn

# ۲. آپلود کدها و فایل فشرده داده
colab upload -s nds bot_app/management/commands/nds_backtest_core.py /content/nds_backtest_core.py
colab upload -s nds bot_app/management/commands/backtest_nds_csv.py /content/backtest_nds_csv.py   
colab upload -s nds bot_app/management/commands/run_colab_backtest.py /content/run_colab_backtest.py
colab upload -s nds nds_bot/nds_engine.py /content/nds_engine.py
colab upload -s nds nds_bot/dva_ar_engine.py /content/dva_ar_engine.py
colab upload -s nds data/DAT_MT_XAUUSD_M1_2025.zip /content/data.zip
colab upload -s nds bot_app/management/commands/unpack.py /content/unpack.py   

# ۳. اجرا
colab exec -s nds -f bot_app/management/commands/unpack.py 
$env:PYTHONUTF8 = "1"   
colab exec -s nds -f bot_app/management/commands/run_colab_backtest.py

# ۴. دانلود گزارش و بستن سشن
colab download -s nds /content/nds_csv_report.html .\backtest_reports\nds_csv_report.html
colab stop -s nds