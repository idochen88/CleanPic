import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),#מאזן ערכים כדי שהרשת תלמד טוב יותר 
            nn.ReLU(), #הופך כל ערך שלילי ל - 0 ומשאיר חיובי, כך לומד דברים מסובכים
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.down1 = DoubleConv(4, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        # Bottleneck
        #פחות רזולוציה יותר עומק
        self.middle = DoubleConv(64, 128)

        # Decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64, 32)

        # Output
        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.down1(x)      # [B, 32, 256, 256]
        x2 = self.pool1(x1)     # [B, 32, 128, 128]

        x3 = self.down2(x2)     # [B, 64, 128, 128]
        x4 = self.pool2(x3)     # [B, 64, 64, 64]

        # Bottleneck
        x5 = self.middle(x4)    # [B, 128, 64, 64]

        # Decoder
        x6 = self.up1(x5)       # [B, 64, 128, 128]
        x6 = torch.cat([x6, x3], dim=1)   # [B, 128, 128, 128]
        x6 = self.dec1(x6)      # [B, 64, 128, 128]

        x7 = self.up2(x6)       # [B, 32, 256, 256]
        x7 = torch.cat([x7, x1], dim=1)   # [B, 64, 256, 256]
        x7 = self.dec2(x7)      # [B, 32, 256, 256]

        out = self.final(x7)    # [B, 1, 256, 256]
        return out