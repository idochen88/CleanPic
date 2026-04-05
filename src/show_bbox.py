import cv2
import numpy as np

# טוען את התמונה ומשנה גודל ל-256x256 כמו ב-pipeline
img = cv2.imread("data/seg/images/img001.jpg")
img = cv2.resize(img, (256, 256))

# מצייר את ה-bbox על התמונה
x1, y1, x2, y2 = 10, 50, 80, 240
cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)# מלבן ירוק

# מציג את התמונה
cv2.imshow("bbox preview - לחץ על התמונה לקבל קורדינטות", img)

# מדפיס קורדינטות כשלוחצים על העכבר
def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"קורדינטות: x={x}, y={y}")

cv2.setMouseCallback("bbox preview - לחץ על התמונה לקבל קורדינטות", on_click)
cv2.waitKey(0)
cv2.destroyAllWindows()
