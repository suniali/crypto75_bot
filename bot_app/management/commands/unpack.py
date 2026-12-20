import os
import shutil
import zipfile

zip_path = "/content/data.zip"
extracted_csv = "/content/DAT_MT_XAUUSD_M1_2025.csv"
target_csv = "/content/data.csv"

with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall("/content/")

if os.path.exists(extracted_csv):
    shutil.move(extracted_csv, target_csv)
    print("OK ->", target_csv)
else:
    print("Extracted files:", os.listdir("/content"))