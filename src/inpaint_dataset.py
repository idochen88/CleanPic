import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import cv2





class InpaintDataset(Dataset):
    def __init__(self, root_dir):
        self.root = Path(root_dir)
        self.gt_dir = self.root / "gt"
        self.masked_dir = self.root / "masked"
        self.mask_dir = self.root / "masks"

        # טוען רק קבצים שיש להם gt + masked + mask תואמים
        all_files = sorted(os.listdir(self.gt_dir))
        self.filenames = [
            f for f in all_files
            if (self.masked_dir / f).exists()
            and (self.mask_dir / f.replace(".jpg", ".png")).exists()
        ]

        self.transform = transforms.ToTensor()# ממיר תמונה ל טנסור

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]

        gt = Image.open(self.gt_dir / name).convert("RGB")
        masked = Image.open(self.masked_dir / name).convert("RGB")
        mask = Image.open(self.mask_dir / name.replace(".jpg", ".png")).convert("L")

        # random horizontal flip
        if random.random() > 0.5:
            gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
            masked = masked.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # random brightness
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            gt = ImageEnhance.Brightness(gt).enhance(factor)
            masked = ImageEnhance.Brightness(masked).enhance(factor)

        # random blur
        if random.random() > 0.7:
            gt = gt.filter(ImageFilter.GaussianBlur(radius=1))
            masked = masked.filter(ImageFilter.GaussianBlur(radius=1))

        # random shift
        if random.random() > 0.7:
            tx = random.randint(-10, 10)
            ty = random.randint(-10, 10)
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            w, h = gt.size
            gt = Image.fromarray(cv2.warpAffine(np.array(gt), M, (w, h), borderMode=cv2.BORDER_REFLECT))
            masked = Image.fromarray(cv2.warpAffine(np.array(masked), M, (w, h), borderMode=cv2.BORDER_REFLECT))
            mask = Image.fromarray(cv2.warpAffine(np.array(mask), M, (w, h), borderMode=cv2.BORDER_REFLECT))

        #ממיר את שלושת התמונות ל טנסור
        gt = self.transform(gt)
        masked = self.transform(masked)
        mask = self.transform(mask)

        # חיבור הערוצים
        input_tensor = torch.cat([masked, mask], dim=0)

        return input_tensor, gt# מחזיר טנסור של מספר הערוצים ואת התמונה המקורית