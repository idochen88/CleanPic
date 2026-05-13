import cv2
import torch
import numpy as np
from pathlib import Path
from torchvision import transforms
from PIL import Image

from seg_model import UNet
from inpaint_model import InpaintNet
from srcnn_model import SRCNN


def run_pipeline(img_path, x1, y1, x2, y2, output_path="data/output/result_pipeline.jpg"):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # --- טעינת המודלים ---
    seg_model = UNet().to(device)
    seg_model.load_state_dict(torch.load("seg_model.pth", map_location=device))
    seg_model.eval()# מצב הסקה - לא אימון

    inpaint_model = InpaintNet().to(device)
    inpaint_model.load_state_dict(torch.load("inpaint_model.pth", map_location=device))
    inpaint_model.eval()# מצב הסקה - לא אימון

    # מודל שלישי: SRCNN מחדד את התוצאה של האינפיינטינג
    srcnn_model = SRCNN().to(device)
    srcnn_model.load_state_dict(torch.load("srcnn_model.pth", map_location=device))
    srcnn_model.eval()

    # --- שלב 1: טעינת תמונה ועיבוד מקדים ---
    original_bgr = cv2.imread(img_path)
    orig_h, orig_w = original_bgr.shape[:2]  # שמירת גודל מקורי להחזרה בסוף
    original_bgr = cv2.resize(original_bgr, (256, 256))# שינוי גודל אחיד לעבודה
    h, w = original_bgr.shape[:2]

    # --- שלב 2: יצירת bounding box לפי קואורדינטות המשתמש ---
    bbox_mask = np.zeros((h, w), dtype=np.float32)
    bbox_mask[y1:y2, x1:x2] = 1.0# סימון אזור האובייקט

    # --- שלב 3: הרצת מודל הסגמנטציה ---
    image_tensor = torch.tensor(original_bgr / 255.0).permute(2, 0, 1).float()
    bbox_tensor = torch.tensor(bbox_mask).unsqueeze(0).float()
    seg_input = torch.cat([image_tensor, bbox_tensor], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = seg_model(seg_input)
        pred = torch.sigmoid(pred)# הופך את הפלט לערכים בין 0-1

    pred_mask = pred.squeeze().cpu().numpy()

    # --- שלב 4: עיבוד המסכה ---
    binary = (pred_mask > 0.1).astype(np.uint8) * 255# סף נמוך יותר לכיסוי טוב יותר

    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)# הסרת רעש קטן

    dilation_kernel = np.ones((5, 5), np.uint8)
    binary = cv2.dilate(binary, dilation_kernel, iterations=1)# הרחבת המסכה

    binary = cv2.GaussianBlur(binary, (3, 3), 0)  # רכוך קל לגבולות חדים יותר

    alpha = binary.astype(np.float32) / 255.0  # alpha map לשילוב עדין

    # --- שלב 5: יצירת תמונה ממוסכת לקלט של האינפיינטינג ---
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    masked_rgb = original_rgb.copy()
    masked_rgb[alpha > 0.5] = 0  # מחיקת אזור האובייקט

    # --- שלב 6: הרצת מודל האינפיינטינג ---
    transform = transforms.ToTensor()
    masked_pil = Image.fromarray(masked_rgb)
    mask_pil = Image.fromarray((alpha * 255).astype(np.uint8))

    img_tensor = transform(masked_pil)# [3, H, W]
    # מסכה בינארית לקלט המודל — תואמת לדאטה שאומן עליו
    binary_mask_pil = Image.fromarray(((alpha > 0.5) * 255).astype(np.uint8))
    mask_tensor = transform(binary_mask_pil)# [1, H, W]
    inpaint_input = torch.cat([img_tensor, mask_tensor], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        output = inpaint_model(inpaint_input)# מילוי האזור החסר

    output_np = np.array(transforms.ToPILImage()(output.squeeze(0).cpu()))

    # --- שלב 6ב: SRCNN מחדד את אזור האינפיינטינג (מנוטרל כרגע) ---
    # inpaint_tensor = transform(Image.fromarray(output_np)).unsqueeze(0).to(device)
    # with torch.no_grad():
    #     sharpened = srcnn_model(inpaint_tensor)
    # output_np = np.array(transforms.ToPILImage()(sharpened.squeeze(0).clamp(0, 1).cpu()))

    # --- שלב 7: שילוב — שומרים מקור מחוץ למסכה, מודל רק בתוך המסכה ---
    alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)  # הרחבת alpha ל-3 ערוצים
    blended = (output_np * alpha_3ch + original_rgb * (1 - alpha_3ch)).astype(np.uint8)
    output_img = Image.fromarray(blended)
    if orig_w != 256 or orig_h != 256:  # החזרת התמונה לגודל המקורי
        output_img = output_img.resize((orig_w, orig_h), Image.LANCZOS)

    # --- שלב 8: שמירת התוצאה ---
    Path("data/output").mkdir(parents=True, exist_ok=True)
    output_img.save(output_path)
    print(f"✅ Pipeline done! Result saved to {output_path}")


if __name__ == "__main__":
    # דוגמה לשימוש - תמונה עם bounding box ידני
    run_pipeline(
        img_path="data/seg/images/img001.jpg",
        x1=27, y1=100, x2=67, y2=234  # bbox מדויק לגלשן הכחול השמאלי
    )
