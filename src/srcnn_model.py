import torch.nn as nn


class SRCNN(nn.Module):
    # מודל שמחדד תמונה מטושטשת — רץ אחרי האינפיינטינג
    def __init__(self):
        super().__init__()

        # שלב 1: מוציא features מהתמונה המטושטשת
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True)
        )

        # שלב 2: ממפה features לייצוג פנימי
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )

        # שלב 3: בונה חזרה את התמונה החדה
        self.layer3 = nn.Conv2d(32, 3, kernel_size=5, padding=2)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)
