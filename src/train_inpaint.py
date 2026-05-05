import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from inpaint_dataset import InpaintDataset
from inpaint_model import InpaintNet, PatchGAN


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
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = InpaintDataset("data/train")
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

    # --- Generator ---
    generator = InpaintNet().to(device)
    gen_ckpt = "inpaint_model.pth"
    if os.path.exists(gen_ckpt):
        generator.load_state_dict(torch.load(gen_ckpt, map_location=device))
        print("✅ Loaded existing generator weights (fine-tuning)")
    else:
        print("ℹ️ No saved generator found, training from scratch")

    # --- Discriminator ---
    discriminator = PatchGAN().to(device)
    disc_ckpt = "discriminator_model.pth"
    if os.path.exists(disc_ckpt):
        discriminator.load_state_dict(torch.load(disc_ckpt, map_location=device))
        print("✅ Loaded existing discriminator weights (fine-tuning)")
    else:
        print("ℹ️ No saved discriminator found, training from scratch")

    # --- Loss Functions ---
    pixel_loss = nn.L1Loss()
    perceptual_loss = PerceptualLoss().to(device)
    adv_loss = nn.BCEWithLogitsLoss()  # לא צריך sigmoid לפני — יותר יציב מספרית

    # --- Optimizers ---
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0001)
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0001)

    epochs = 20

    for epoch in range(epochs):
        total_g_loss = 0
        total_d_loss = 0

        for inputs, gt in dataloader:
            inputs = inputs.to(device)
            gt = gt.to(device)

            preds = generator(inputs)

            # === אימון הדיסקרימינטור ===
            optimizer_D.zero_grad()

            real_pred = discriminator(gt)
            fake_pred = discriminator(preds.detach())  # detach — לא מעדכנים את הגנרטור כאן

            d_real = adv_loss(real_pred, torch.ones_like(real_pred))
            d_fake = adv_loss(fake_pred, torch.zeros_like(fake_pred))
            d_loss = (d_real + d_fake) * 0.5

            d_loss.backward()
            optimizer_D.step()

            # === אימון הגנרטור ===
            optimizer_G.zero_grad()

            fake_pred_for_g = discriminator(preds)  # הפעם בלי detach — רוצים לעדכן את הגנרטור
            g_adv = adv_loss(fake_pred_for_g, torch.ones_like(fake_pred_for_g))  # הגנרטור רוצה שהדיסק יחשוב שזה אמיתי

            g_loss = (
                pixel_loss(preds, gt)
                + 0.1 * perceptual_loss(preds, gt)
                + 0.01 * g_adv  # משקל קטן כדי לא לאבד את היציבות
            )

            g_loss.backward()
            optimizer_G.step()

            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()

        avg_g = total_g_loss / len(dataloader)
        avg_d = total_d_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} - G Loss: {avg_g:.4f} | D Loss: {avg_d:.4f}")

    torch.save(generator.state_dict(), gen_ckpt)
    torch.save(discriminator.state_dict(), disc_ckpt)
    print("✅ Generator and Discriminator saved!")


if __name__ == "__main__":
    train()
