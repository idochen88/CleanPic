import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path
import numpy as np

from inpaint_model import SimpleInpaintNet


def predict():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = SimpleInpaintNet().to(device)
    model.load_state_dict(torch.load("inpaint_model.pth", map_location=device))
    model.eval()

    transform = transforms.ToTensor()

    img_path = "data/input/img.jpg"
    mask_path = "data/masks/mask.png"

    img = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    img = transform(img)
    mask = transform(mask)

    input_tensor = torch.cat([img, mask], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)

    output = output.squeeze(0).cpu()

    output_img = transforms.ToPILImage()(output)# ממיר חזרה לתמונה

    Path("data/output").mkdir(parents=True, exist_ok=True)
    output_img.save("data/output/result_dl.jpg")# שמירת התמונה החדשה

    print("✅ Saved deep learning result!")


if __name__ == "__main__":
    predict()