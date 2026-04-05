import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from inpaint_dataset import InpaintDataset
from inpaint_model import InpaintNet


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # טוען VGG16 מאומן ולוקח רק את שכבות ה-features
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        # משתמש רק ב-8 השכבות הראשונות (relu2_2) לקבלת features של מרקם
        self.features = nn.Sequential(*list(vgg.features)[:8]).eval()
        # מקפיא את המשקולות של VGG - לא רוצים לאמן אותו
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        # משווה את ה-features של התמונה המנובאת מול האמיתית
        return nn.functional.l1_loss(self.features(pred), self.features(target))




def train():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")# אם יש gpu

    dataset = InpaintDataset("data/train")
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)# 8 תמונות בכל צעד

    model = InpaintNet().to(device)

# החלק של הטעינה - כלומר מצלם את הזיכרון כך שאני לא אתחיל מאפס אלא מאותו מקום
    ckpt_path = "inpaint_model.pth"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("✅ Loaded existing weights from inpaint_model.pth (resume training)")
    else:
        print("ℹ️ No saved model found, training from scratch")

#

    pixel_loss = nn.L1Loss()# כמה התמונה שהמודל יצר שונה מהאמת ברמת הפיקסלים
    perceptual_loss = PerceptualLoss().to(device)# הפסד שמשווה מרקמים ולא רק פיקסלים
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)# מעדכן את המשקולות

    epochs = 20

    for epoch in range(epochs):
        total_loss = 0

        for inputs, gt in dataloader:
            inputs = inputs.to(device)
            gt = gt.to(device)

            preds = model(inputs)# מודל מנחש
            loss_pixel = pixel_loss(preds, gt)# הפסד פיקסלי - L1
            loss = loss_pixel# בינתיים רק L1 לבדיקה

            optimizer.zero_grad()
            loss.backward()#מחשב איך כל משקל תרם לטעות
            optimizer.step()#משנה את המשקלים כדי להקטין את הטעות

            total_loss += loss.item()# סכום הטעות

        avg_loss = total_loss / len(dataloader)# ממוצע הפסד לכל batch
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "inpaint_model.pth")
    print("✅ Model saved!")






if __name__ == "__main__":
    train()
