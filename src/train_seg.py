import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from seg_dataset import SegDataset
from seg_model import SimpleUNet




class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )

        return 1.0 - dice





def train():
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    dataset = SegDataset(
        "data/seg/images",
        "data/seg/masks"
    )

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = SimpleUNet().to(device)

    ckpt_path = "seg_model.pth"

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Loaded existing seg_model.pth (resume training)")
    else:
        print("No saved model found, training from scratch")
        

    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 70

    for epoch in range(epochs):# האימון
        model.train()
        total_loss = 0

        for images, masks in dataloader:
            images = images.to(device)#לוודא שהתמונות והמודל נמצאים באותו מקום כלומר בכרטיס מסך 
            masks = masks.to(device)

            preds = model(images)#לוודא שהתמונות והמודל נמצאים באותו מקום או מעבד או כרטיס מסך 

            loss_bce = bce_loss(preds, masks)
            loss_dice = dice_loss(preds, masks)
            loss = loss_bce + loss_dice

            optimizer.zero_grad()
            loss.backward()# איך לשנות את המשקולות על מנת להפחית בטעות
            optimizer.step() # מעדכן את המשקולות

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    # 6) שמירה
    torch.save(model.state_dict(), "seg_model.pth")# שמירת המודל בסוף אימון -> קובץ שמכיל את כל המשוקולות
    print("✅ seg_model.pth saved!")


if __name__ == "__main__":
    train()