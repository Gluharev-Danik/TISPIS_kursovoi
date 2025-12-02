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
from facenet_pytorch import MTCNN
import tkinter as tk
from tkinter import simpledialog, messagebox

# Константы
MODEL_PATH = "sobriety_app/sobriety_model.pth"
IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

# Модель
class SobrietyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.resnet50(pretrained=False)
        self.base.fc = nn.Linear(self.base.fc.in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.base(x))

# Загрузка модели
model = SobrietyModel()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Преобразования
transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

root = tk.Tk()
root.withdraw()

choice = messagebox.askquestion("Источник видео", "Использовать веб-камеру? (Да - вебкамера, Нет - IP-камера)")
if choice == 'yes':
    video_source = 0
else:
    video_source = simpledialog.askstring("Введите адрес потока", "Пример: rtsp://user:pass@192.168.0.1:554/stream",
                                          parent=root)
    if video_source is None or video_source.strip() == "":
        messagebox.showerror("Ошибка", "Адрес потока не введён.")
        exit()

cap = cv2.VideoCapture(video_source)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    messagebox.showerror("Ошибка", "Не удалось открыть видеопоток.\nПроверьте адрес или подключение к камере.")
    exit()

mtcnn = MTCNN(keep_all=True, device=DEVICE)

last_predictions = []
last_update_time = 0
UPDATE_INTERVAL = 1.5

exit_button_coords = (10, 10, 10 + 80, 10 + 30)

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
                prob = model(input_tensor).item()

            new_predictions.append(prob)

        last_predictions = new_predictions
        last_update_time = current_time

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

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
        text_x = x1
        text_y = y2 + text_size[1] + 5

        cv2.rectangle(frame,
                      (text_x, text_y - text_size[1] - 5),
                      (text_x + text_size[0], text_y + 5),
                      color, -1)
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)

    button_text = "Exit"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    text_size, _ = cv2.getTextSize(button_text, font, font_scale, thickness)

    padding_x = 10
    padding_y = 10

    x1, y1 = 10, 10
    x2 = x1 + text_size[0] + 2 * padding_x
    y2 = y1 + text_size[1] + 2 * padding_y
    exit_button_coords = (x1, y1, x2, y2)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 50, 50), -1)
    cv2.putText(frame, button_text,
                (x1 + padding_x, y2 - padding_y),
                font, font_scale, (255, 255, 255), thickness)

    cv2.imshow('Sobriety Detection (MTCNN)', frame)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break

    def mouse_callback(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            ex1, ey1, ex2, ey2 = exit_button_coords
            if ex1 <= mx <= ex2 and ey1 <= my <= ey2:
                cap.release()
                cv2.destroyAllWindows()
                exit()

    cv2.setMouseCallback('Sobriety Detection (MTCNN)', mouse_callback)

cap.release()
cv2.destroyAllWindows()
