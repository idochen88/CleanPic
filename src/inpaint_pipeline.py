import os
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def random_free_form_mask(h: int, w: int,
                          max_strokes: int = 12,
                          max_vertices: int = 18,
                          max_length: int = 120,
                          max_brush: int = 30) -> np.ndarray:
    """
    יוצר מסכה אקראית בסגנון 'קשקושים' (כמו חורים אמיתיים).
    מחזיר mask uint8 בגודל (h,w) עם ערכים 0/255.
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    num_strokes = random.randint(1, max_strokes)
    for _ in range(num_strokes):
        num_vertices = random.randint(2, max_vertices)

        # נקודת התחלה
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)

        for _ in range(num_vertices):
            angle = random.uniform(0, 2 * np.pi)
            length = random.randint(10, max_length)
            brush = random.randint(5, max_brush)

            x2 = int(np.clip(x + length * np.cos(angle), 0, w - 1))
            y2 = int(np.clip(y + length * np.sin(angle), 0, h - 1))

            cv2.line(mask, (x, y), (x2, y2), 255, thickness=brush)
            cv2.circle(mask, (x2, y2), brush // 2, 255, thickness=-1)

            x, y = x2, y2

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
    max_images = 1000  # מגביל את מספר התמונות כדי לקבל ~5000 דוגמאות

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
            mask = random_free_form_mask(size, size)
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