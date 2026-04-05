import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from seg_model import SimpleUNet


def create_bbox_mask_from_coords(height, width, x1, y1, x2, y2):
    mask = np.zeros((height, width), dtype=np.float32)
    mask[y1:y2, x1:x2] = 1.0
    return mask


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = SimpleUNet().to(device) # יוצר את המודל
    model.load_state_dict(torch.load("seg_model.pth", map_location=device)) # טוען את המשקלים
    model.eval() # לא באימון 

    #טעינת התמונה
    img_path = "data/seg/images/img001.jpg"
    original_bgr = cv2.imread(img_path)
    original_bgr = cv2.resize(original_bgr, (256, 256))

    h, w = original_bgr.shape[:2]

    # הגדרה ידנית של ה bounding box
    x1, y1 = 33, 104
    x2, y2 = 66, 230

    bbox_mask = create_bbox_mask_from_coords(h, w, x1, y1, x2, y2)# יצירת ה bounding box למסכה

    image = original_bgr / 255.0 #נרמול
    image = torch.tensor(image).permute(2, 0, 1).float()
    bbox_mask_tensor = torch.tensor(bbox_mask).unsqueeze(0).float()

    input_tensor = torch.cat([image, bbox_mask_tensor], dim=0).unsqueeze(0).to(device) #הקלט למודל

    with torch.no_grad():
        pred = model(input_tensor)
        pred = torch.sigmoid(pred)

    pred_mask = pred.squeeze().cpu().numpy()
    print("pred min/max:", pred_mask.min(), pred_mask.max())

    binary = (pred_mask > 0.2).astype(np.uint8) * 255

    # החלקת גבולות
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # הרחבת אזור המסכה
    dilation_kernel = np.ones((5, 5), np.uint8)
    binary = cv2.dilate(binary, dilation_kernel, iterations=1)

    # החלקה גאוסיאנית לגבולות רכים
    binary = cv2.GaussianBlur(binary, (7, 7), 0)

    # alpha map לשילוב עדין
    alpha = binary.astype(np.float32) / 255.0

    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("BBox mask")
    plt.imshow(bbox_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Pred mask (prob)")
    plt.imshow(pred_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Pred mask (binary)")
    plt.imshow(binary, cmap="gray")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()