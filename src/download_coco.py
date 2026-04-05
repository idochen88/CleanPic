import urllib.request
import zipfile
from pathlib import Path
import shutil

# תיקיית היעד לתמונות
OUTPUT_DIR = Path("data/train/images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEMP_ZIP = Path("data/coco_val.zip")
TEMP_DIR = Path("data/coco_temp")

# קישור ל-COCO 2017 validation set - 5000 תמונות, כ-1GB
COCO_URL = "http://images.cocodataset.org/zips/val2017.zip"

print("מוריד COCO val2017 (~1GB)...")

# מוריד עם progress bar
def show_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    percent = min(downloaded / total_size * 100, 100)
    print(f"\r{percent:.1f}%", end="", flush=True)

urllib.request.urlretrieve(COCO_URL, TEMP_ZIP, show_progress)
print("\n✅ הורדה הסתיימה")

print("מחלץ תמונות...")
with zipfile.ZipFile(TEMP_ZIP, 'r') as zip_ref:
    zip_ref.extractall(TEMP_DIR)# מחלץ לתיקייה זמנית

# מעביר את התמונות לתיקייה הנכונה
extracted_images = list((TEMP_DIR / "val2017").glob("*.jpg"))
for img_path in extracted_images:
    shutil.move(str(img_path), str(OUTPUT_DIR / img_path.name))

# מנקה קבצים זמניים
TEMP_ZIP.unlink()# מוחק את ה-zip
shutil.rmtree(TEMP_DIR)# מוחק את התיקייה הזמנית

print(f"✅ הועברו {len(extracted_images)} תמונות ל-{OUTPUT_DIR}")
print("עכשיו אפשר להריץ את inpaint_pipeline.py")
