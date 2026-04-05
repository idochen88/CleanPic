import cv2
import numpy as np
from pathlib import Path
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

# --- הגדרות ---
IMAGES_DIR = Path("data/train/images")# תיקיית התמונות
MASKS_DIR = Path("data/seg/masks")# תיקיית המסכות שתיווצר
IMAGES_OUT_DIR = Path("data/seg/images")# תיקיית התמונות לסגמנטציה
SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"# קובץ המשקלים של SAM
MODEL_TYPE = "vit_b"# גרסה קטנה ומהירה של SAM
MAX_IMAGES = 200# כמה תמונות לעבד

MASKS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- טעינת מודל SAM ---
print("טוען את מודל SAM...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.eval()

# יוצר מסכות אוטומטי לכל האובייקטים בתמונה
mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=16,# כמה נקודות לסרוק בתמונה
    pred_iou_thresh=0.88,# סף איכות המסכה
    min_mask_region_area=500# גודל מינימלי של אובייקט
)


def pick_best_mask(masks, img_h, img_w):
    """בוחר מסכה בגודל סביר - לא קטנה מדי ולא גדולה מדי"""
    img_area = img_h * img_w
    suitable = []

    for m in masks:
        area = m["area"]
        ratio = area / img_area
        # מסכה שמכסה בין 5% ל-40% מהתמונה
        if 0.05 < ratio < 0.40:
            suitable.append(m)

    if not suitable:
        return None

    # בוחר את המסכה הכי גדולה מבין המתאימות
    return max(suitable, key=lambda m: m["area"])


image_paths = list(IMAGES_DIR.glob("*.jpg")) + list(IMAGES_DIR.glob("*.png"))
image_paths = image_paths[:MAX_IMAGES]# מגביל את מספר התמונות

if not image_paths:
    print("לא נמצאו תמונות בתיקייה!")
else:
    print(f"מעבד {len(image_paths)} תמונות...")
    saved = 0

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        img_bgr = cv2.resize(img_bgr, (256, 256))# שינוי גודל אחיד
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)# SAM עובד עם RGB
        h, w = img_rgb.shape[:2]

        masks = mask_generator.generate(img_rgb)# מייצר מסכות לכל האובייקטים

        best = pick_best_mask(masks, h, w)

        if best is None:
            print(f"לא נמצאה מסכה מתאימה עבור {img_path.name}, מדלג")
            continue

        # ממיר את המסכה ל-uint8 (0 או 255)
        mask_out = (best["segmentation"].astype(np.uint8)) * 255

        save_name = f"{saved:05d}.png"
        img_save_name = f"{saved:05d}.jpg"

        cv2.imwrite(str(MASKS_DIR / save_name), mask_out)# שומר מסכה
        cv2.imwrite(str(IMAGES_OUT_DIR / img_save_name), img_bgr)# שומר תמונה

        saved += 1
        print(f"✅ [{saved}/{len(image_paths)}] {img_path.name}")

    print(f"\nסיום! נוצרו {saved} זוגות תמונה+מסכה ב-data/seg/")
