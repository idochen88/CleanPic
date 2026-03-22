import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image





class InpaintDataset(Dataset):
    def __init__(self, root_dir):
        self.root = Path(root_dir)
        self.gt_dir = self.root / "gt"
        self.masked_dir = self.root / "masked"
        self.mask_dir = self.root / "masks"

        self.filenames = sorted(os.listdir(self.gt_dir))

        self.transform = transforms.ToTensor()# ממיר תמונה ל טנסור

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]

        gt = Image.open(self.gt_dir / name).convert("RGB")
        masked = Image.open(self.masked_dir / name).convert("RGB")
        mask = Image.open(self.mask_dir / name.replace(".jpg", ".png")).convert("L")

        #ממיר את שלושת התמונות ל טנסור
        gt = self.transform(gt)
        masked = self.transform(masked)
        mask = self.transform(mask)

        # חיבור הערוצים
        input_tensor = torch.cat([masked, mask], dim=0)

        return input_tensor, gt# מחזיר טנסור של מספר הערוצים ואת התמונה המקורית