import os
import sys
import cv2
import torch
import torchvision.models as models
import torch.nn as nn
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import time
from facenet_pytorch.models.mtcnn import MTCNN, PNet, RNet, ONet
import tkinter as tk
from tkinter import simpledialog, messagebox

# Для корректной работы PyInstaller
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


# Пути к весам
P_NET_PATH = resource_path("sobriety_app/pnet.pt")
R_NET_PATH = resource_path("sobriety_app/rnet.pt")
O_NET_PATH = resource_path("sobriety_app/onet.pt")
MODEL_PATH = resource_path("sobriety_app/sobriety_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224

print(f"PNet path: {P_NET_PATH}, exists: {os.path.exists(P_NET_PATH)}")
print(f"RNet path: {R_NET_PATH}, exists: {os.path.exists(R_NET_PATH)}")
print(f"Onet path: {O_NET_PATH}, exists: {os.path.exists(O_NET_PATH)}")

class SobrietyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.resnet50(pretrained=False)
        self.base.fc = nn.Linear(self.base.fc.in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.base(x))

# Загрузка модели трезвости
try:
    sobriety_model = SobrietyModel()
    sobriety_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    sobriety_model.to(DEVICE)
    sobriety_model.eval()
except Exception as e:
    messagebox.showerror("Ошибка", f"Не удалось загрузить модель трезвости:\n{e}")
    sys.exit()

transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# Выбор источника видео
root = tk.Tk()
root.withdraw()
choice = messagebox.askquestion("Источник видео", "Использовать веб-камеру? (Да - вебкамера, Нет - IP-камера)")
if choice == 'yes':
    video_source = 0
else:
    video_source = simpledialog.askstring(
        "Введите адрес потока",
        "Пример: rtsp://user:pass@192.168.0.1:554/stream",
        parent=root
    )
    if not video_source:
        messagebox.showerror("Ошибка", "Адрес потока не введён.")
        sys.exit()

cap = cv2.VideoCapture(video_source)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    messagebox.showerror("Ошибка", "Не удалось открыть видеопоток.")
    sys.exit()

# Загрузка весов MTCNN вручную
try:
    # Загрузка весов
    pnet_weights = torch.load(P_NET_PATH, map_location="cpu")
    rnet_weights = torch.load(R_NET_PATH, map_location="cpu")
    onet_weights = torch.load(O_NET_PATH, map_location="cpu")

    print("PNet weights keys:", pnet_weights.keys())
    print("RNet weights keys:", rnet_weights.keys())
    print("ONet weights keys:", onet_weights.keys())

    # Создание моделей без автоматической загрузки весов
    pnet = PNet().eval()
    rnet = RNet().eval()
    onet = ONet().eval()

    # Назначение весов
    pnet.load_state_dict(pnet_weights)
    rnet.load_state_dict(rnet_weights)
    onet.load_state_dict(onet_weights)

    # Создание экземпляра MTCNN
    mtcnn = MTCNN(
        weights=None,
        device="cpu",
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        min_face_size=20,
        image_size=160,
        margin=14,
        post_process=True
    )

    # Подмена моделей
    mtcnn.pnet = pnet
    mtcnn.rnet = rnet
    mtcnn.onet = onet

    # Проверка, что подстановка прошла успешно
    print("MTCNN инициализирован. Используемые модели:")
    print("PNet:", mtcnn.pnet)
    print("RNet:", mtcnn.rnet)
    print("ONet:", mtcnn.onet)

except Exception as e:
    messagebox.showerror("Ошибка", f"Не удалось загрузить MTCNN модели:\n{e}")
    sys.exit()

# Настройки
last_predictions = []
last_update_time = 0
UPDATE_INTERVAL = 1.5
exit_button_coords = (10, 10, 90, 40)

def mouse_callback(event, mx, my, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1, x2, y2 = exit_button_coords
        if x1 <= mx <= x2 and y1 <= my <= y2:
            cap.release()
            cv2.destroyAllWindows()
            sys.exit()

cv2.namedWindow('Sobriety Detection')
cv2.setMouseCallback('Sobriety Detection', mouse_callback)

# Основной цикл
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb_frame)
    current_time = time.time()

    if boxes is None:
        boxes = []

    if current_time - last_update_time > UPDATE_INTERVAL:
        new_predictions = []
        for box in boxes:
            x1, y1, x2, y2 = [int(b) for b in box]
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue
            face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
            face_np = np.array(face_pil)
            augmented = transform(image=face_np)
            input_tensor = augmented['image'].unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                prob = sobriety_model(input_tensor).item()
            new_predictions.append(prob)
        last_predictions = new_predictions
        last_update_time = current_time

    # Отрисовка рамок и вероятностей
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(b) for b in box]
        color = (0, 0, 255)
        if i < len(last_predictions):
            prob = last_predictions[i]
            text = f"Sobriety: {prob * 100:.1f}%"
            if prob >= 0.5:
                color = (0, 255, 0)
        else:
            text = "Sobriety: ---%"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y2 + 5), (x1 + text_size[0], y2 + 25), color, -1)
        cv2.putText(frame, text, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Кнопка "Выход"
    x1, y1, x2, y2 = exit_button_coords
    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 50, 50), -1)
    cv2.putText(frame, "Exit", (x1 + 10, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow('Sobriety Detection', frame)
    if cv2.waitKey(1) == 27:  # Esc
        break

cap.release()
cv2.destroyAllWindows()
