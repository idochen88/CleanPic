import os
import cv2
import torch
from torch.utils.data import Dataset
import random
import numpy as np


class SegDataset(Dataset):

    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.images)

    def create_bbox_mask(self, mask):
        ys, xs = np.where(mask > 0)

        if len(xs) == 0 or len(ys) == 0:
            return np.zeros_like(mask, dtype=np.float32)

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        # הוספת רעש קטן ל-bbox כדי לדמות משתמש שלא מדייק
        h, w = mask.shape
        margin = 10

        x_min = max(0, x_min - random.randint(0, margin))
        y_min = max(0, y_min - random.randint(0, margin))
        x_max = min(w, x_max + random.randint(0, margin))
        y_max = min(h, y_max + random.randint(0, margin))

        bbox_mask = np.zeros_like(mask, dtype=np.float32) #יוצר מסיכה ריקה
        bbox_mask[y_min:y_max, x_min:x_max] = 1.0 #ממלא את האיזור של הbbox

        return bbox_mask

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)

        # random horizontal flip
        if random.random() > 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        # random brightness
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            image = np.clip(image * factor, 0, 255).astype(np.uint8)

        # random blur
        if random.random() > 0.7:
            image = cv2.GaussianBlur(image, (3, 3), 0)

        # random shift
        if random.random() > 0.7:
            tx = random.randint(-10, 10)
            ty = random.randint(-10, 10)

            M = np.float32([[1, 0, tx], [0, 1, ty]])

            image = cv2.warpAffine(
                image,
                M,
                (image.shape[1], image.shape[0]),
                borderMode=cv2.BORDER_REFLECT
            )
            mask = cv2.warpAffine(
                mask,
                M,
                (mask.shape[1], mask.shape[0]),
                borderMode=cv2.BORDER_REFLECT
            )

        image = cv2.resize(image, (256, 256))
        mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)

        image = image / 255.0
        mask = mask / 255.0

        bbox_mask = self.create_bbox_mask(mask)

        image = torch.tensor(image).permute(2, 0, 1).float()       # [3,H,W]
        bbox_mask = torch.tensor(bbox_mask).unsqueeze(0).float()   # [1,H,W]
        mask = torch.tensor(mask).unsqueeze(0).float()             # [1,H,W]

        input_tensor = torch.cat([image, bbox_mask], dim=0)        # [4,H,W]

        return input_tensor, mask