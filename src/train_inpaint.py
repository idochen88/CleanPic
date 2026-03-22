import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from inpaint_dataset import InpaintDataset
from inpaint_model import SimpleInpaintNet




def train():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")# אם יש gpu

    dataset = InpaintDataset("data/train")
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)# 8 תמונות בכל צעד

    model = SimpleInpaintNet().to(device)

# החלק של הטעינה - כלומר מצלם את הזיכרון כך שאני לא אתחיל מאפס אלא מאותו מקום
    ckpt_path = "inpaint_model.pth"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("✅ Loaded existing weights from inpaint_model.pth (resume training)")
    else:
        print("ℹ️ No saved model found, training from scratch")

#

    criterion = nn.L1Loss()# כמה התמונה שהמודל יצר שונה מהאמת
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)#מעדכן את המשקולות

    epochs = 5

    for epoch in range(epochs):
        total_loss = 0

        for inputs, gt in dataloader:
            inputs = inputs.to(device)
            gt = gt.to(device)

            preds = model(inputs)#מודל מנחש
            loss = criterion(preds, gt)#מודד כמה הפיקסלים שונים

            optimizer.zero_grad()
            loss.backward()#מחשב איך כל משקל תרם לטעות
            optimizer.step()#משנה את המשקלים כדי להקטין את הטעות

            total_loss += loss.item()# סכום הטעות

        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "inpaint_model.pth")
    print("✅ Model saved!")






if __name__ == "__main__":
    train()
