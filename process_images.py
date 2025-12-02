import cv2
import os

SOURCE_DIR = "dataset"
SOBER_DIR = os.path.join(SOURCE_DIR, "sober")
DRUNK_DIR = os.path.join(SOURCE_DIR, "drunk")

OUTPUT_DIR = "processed_dataset"
PROCESSED_SOBER_DIR = os.path.join(OUTPUT_DIR, "sober")
PROCESSED_DRUNK_DIR = os.path.join(OUTPUT_DIR, "drunk")

os.makedirs(PROCESSED_SOBER_DIR, exist_ok=True)
os.makedirs(PROCESSED_DRUNK_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def process_images(input_dir, output_dir, prefix):
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\nНайдено изображений в {input_dir}: {len(image_files)}")

    count = 1
    for filename in image_files:
        img_path = os.path.join(input_dir, filename)
        print(f"Обработка файла: {filename}")

        img = cv2.imread(img_path)
        if img is None:
            print("Ошибка: Не удалось прочитать изображение.")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_img = img[y:y+h, x:x+w]

            output_filename = f"{prefix}_{count:03d}.jpg"
            output_path = os.path.join(output_dir, output_filename)
            cv2.imwrite(output_path, face_img)
            print(f"Сохранено: {output_path}")
            count += 1
        else:
            print("Лицо не найдено.")

if __name__ == "__main__":

    print("\nОбработка трезвых людей...")
    process_images(SOBER_DIR, PROCESSED_SOBER_DIR, "n")

    print("\nОбработка пьяных людей...")
    process_images(DRUNK_DIR, PROCESSED_DRUNK_DIR, "n")

    print("\nГотово.")
