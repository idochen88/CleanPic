import torch
import torch.nn as nn




class SimpleInpaintNet(nn.Module):
    def __init__(self):
        super().__init__()

# מקודד את התמונה למידע מופשט יותר, יותר עומק, יותר הבנה, יותר מאפיינים
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 64, 3, padding=1), # שלושה ערוצים של התמונה + עורץ אחד של מסיכה = ארבע ערוצים
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
        )
# לוקח את המאפיינים שהמקודד יצר והופך את זה לתמונה
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
