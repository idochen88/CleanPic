import torch
import torch.nn as nn


class PatchGAN(nn.Module):
    # דיסקרימינטור שבודק כל "טלאי" בתמונה — אמיתי או מזויף
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            # שכבה 1: ללא BatchNorm בשכבה הראשונה (מקובל ב-PatchGAN)
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # שכבה 2
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # שכבה 3
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # שכבה 4
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            # פלט: מפת החלטות — כל ערך מייצג טלאי בתמונה
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.model(x)


class GatedConv(nn.Module): #הגדרת שכבה מותאמת אישית
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # קונבולוציה שמחזירה פי 2 ערוצים 
        #חצי ל- features וחצי ל- gate
        self.conv = nn.Conv2d(in_channels, out_channels * 2, kernel_size, stride=stride, padding=padding)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x): # פונקציה שמתארת איך הקלט עובר דרך השכבה
        out = self.conv(x) #מפעיל קונבולציה ומקבל טנזור עם פי 2 ערוצים
        features, gate = out.chunk(2, dim=1)  # מחלק לשניים לאורך ציר הערוצים
        return self.norm(torch.tanh(features) * torch.sigmoid(gate))


class InpaintNet(nn.Module):
  
    def __init__(self):
        super().__init__()

        # ---- Encoder ----
        #מקטין תמונה ומגדיל ערוצים
        #שלב של הבנה של התמונה
       
        self.enc1 = GatedConv(4, 64)

       
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = GatedConv(64, 128)

        
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = GatedConv(128, 256)

        # ---- Bottleneck ----
        #הרשת מבינה מה אמור להיות בתוך ה״חור״
       
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = GatedConv(256, 256) # שכבת עומק עם הרבה מידע

        # ---- Decoder ----
        #מגדיל חזרה את התמונה ומוריד ערוצים
        #בנייה מחדש של התמונה
        
        self.up1 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.dec1 = GatedConv(256 + 256, 256)

        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = GatedConv(128 + 128, 128)

        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = GatedConv(64 + 64, 64)

        # ---- Output ----
        
        self.final = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)           # [B, 64,  256, 256]
        e2 = self.enc2(self.pool1(e1))  # [B, 128, 128, 128]
        e3 = self.enc3(self.pool2(e2))  # [B, 256, 64,  64]

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))  # [B, 256, 32, 32]

        # Decoder + Skip Connections
        d1 = self.up1(b)                        # [B, 256, 64,  64]
        d1 = self.dec1(torch.cat([d1, e3], dim=1))  # [B, 256, 64,  64]

        d2 = self.up2(d1)                       # [B, 128, 128, 128]
        d2 = self.dec2(torch.cat([d2, e2], dim=1))  # [B, 128, 128, 128]

        d3 = self.up3(d2)                       # [B, 64,  256, 256]
        d3 = self.dec3(torch.cat([d3, e1], dim=1))  # [B, 64,  256, 256]

        return torch.sigmoid(self.final(d3))    # [B, 3, 256, 256]
