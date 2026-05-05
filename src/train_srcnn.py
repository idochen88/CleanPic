import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter
import random

from srcnn_model import SRCNN


class SRCNNDataset(Dataset):
    # לוקח תמונות gt, מטשטש אותן → זוגות (מטושטש, חד)
    def __init__(self, gt_dir):
        self.paths = glob.glob(os.path.join(gt_dir, "*.jpg"))
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")

        # יוצר תמונה מטושטשת על ידי Gaussian blur אקראי
        radius = random.uniform(1.0, 3.0)
        blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))

        return self.to_tensor(blurred), self.to_tensor(img)


def train():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = SRCNNDataset("data/train/gt")
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

    model = SRCNN().to(device)

    # טעינת משקולות קיימות אם יש
    ckpt_path = "srcnn_model.pth"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("✅ Loaded existing weights (resume training)")
    else:
        print("ℹ️ Training from scratch")

    loss_fn = nn.MSELoss()  # MSE מקובל ל-SRCNN
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 20

    for epoch in range(epochs):
        total_loss = 0

        for blurred, sharp in dataloader:
            blurred = blurred.to(device)
            sharp = sharp.to(device)

            preds = model(blurred)
            loss = loss_fn(preds, sharp)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

    torch.save(model.state_dict(), ckpt_path)
    print("✅ SRCNN model saved!")


if __name__ == "__main__":
    train()
