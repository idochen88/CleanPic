import os
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def random_rect_mask(h: int, w: int) -> np.ndarray:
    """
    יוצר מסכה מלבנית אקראית — דומה לצורת אובייקט שמשתמש מסמן.
    המלבן ממורכז באזור האמצע של התמונה (לא קצוות).
    מחזיר mask uint8 בגודל (h,w) עם ערכים 0/255.
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    # מרכז המלבן — רק בין רבע לשלושת רבעי מגודל התמונה
    center_y = random.randint(h // 4, 3 * h // 4)
    center_x = random.randint(w // 4, 3 * w // 4)

    # גודל המלבן — לא קטן מ-20px ולא גדול מדי (לפי המרחק מהמרכז לקצה)
    max_half_h = min(center_y, h - center_y)
    max_half_w = min(center_x, w - center_x)

    half_h = random.randint(10, max(10, max_half_h))
    half_w = random.randint(10, max(10, max_half_w))

    y1 = max(0, center_y - half_h)
    y2 = min(h, center_y + half_h)
    x1 = max(0, center_x - half_w)
    x2 = min(w, center_x + half_w)

    mask[y1:y2, x1:x2] = 255
    return mask


def apply_mask(img_bgr: np.ndarray, mask_255: np.ndarray) -> np.ndarray:
    """
    יוצר 'חור' בתמונה ע"י השחרת האזור של המסכה.
    (המודל ילמד למלא את זה חזרה)
    """
    masked = img_bgr.copy()
    masked[mask_255 == 255] = 0
    return masked


def center_crop_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def main():
    in_dir = Path("data/train/images")
    out_masks = Path("data/train/masks")
    out_masked = Path("data/train/masked")
    out_gt = Path("data/train/gt")

    out_masks.mkdir(parents=True, exist_ok=True)
    out_masked.mkdir(parents=True, exist_ok=True)
    out_gt.mkdir(parents=True, exist_ok=True)

    size = 256          # נתחיל ב-256 כדי שיהיה קל ומהיר
    samples_per_image = 5  # כמה דוגמאות לייצר מכל תמונה
    max_images = 10000  # 10,000 תמונות × 5 = 50,000 דוגמאות — כמו Itay Efraim

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
        image_paths += list(in_dir.glob(ext))

    image_paths = image_paths[:max_images]  # לוקח רק את ה-400 הראשונות

    if not image_paths:
        raise FileNotFoundError("לא נמצאו תמונות בתוך data/train/images")

    idx = 0
    for p in tqdm(image_paths, desc="Generating dataset"):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue

        # נחתוך ריבוע באמצע ונשנה ל-256x256 (פשוט להתחלה)
        img = center_crop_square(img)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

        for _ in range(samples_per_image):
            mask = random_rect_mask(size, size)
            masked = apply_mask(img, mask)

            # שמירה מסודרת
            cv2.imwrite(str(out_gt / f"{idx:06d}.jpg"), img)
            cv2.imwrite(str(out_masks / f"{idx:06d}.png"), mask)
            cv2.imwrite(str(out_masked / f"{idx:06d}.jpg"), masked)

            idx += 1

    print(f"✅ Done. Created {idx} samples.")
    print("Check: data/train/gt, data/train/masks, data/train/masked")


if __name__ == "__main__":
    main()