import os
import pandas as pd
from torchvision import transforms
import boneAgeNet as ban
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class FolderDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        self.transform = transform
        self.files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.folder_path, img_name)

        try:
            name_without_ext = os.path.splitext(img_name)[0]
            gender_str = name_without_ext.split('_')[-1]
            gender_val = float(gender_str)
        except Exception:
            print(f"ВНИМАНИЕ: Не удалось определить пол для {img_name}. Используем 1 (мальчик) по умолчанию.")
            gender_val = 1.0

        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)

        gender_tensor = torch.tensor([gender_val], dtype=torch.float32)

        return image, gender_tensor, img_name


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_WEIGHTS = 'bone_age_model_checkpoint.pth'
TEST_FOLDER = './test_images/'
BATCH_SIZE = 16


def run_batch_inference():
    if not os.path.exists(TEST_FOLDER) or not os.listdir(TEST_FOLDER):
        print(f"Положи картинки в папку {TEST_FOLDER} (формат: имя_пол.png)!")
        return

    model = ban.BoneAgeNet().to(DEVICE)
    if os.path.exists(MODEL_WEIGHTS):
        model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
        model.eval()
        print(f"--- Модель загруженаа ---")
    else:
        print(f"Ошибка: Веса {MODEL_WEIGHTS} не найдены!")
        return

    test_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    dataset = FolderDataset(TEST_FOLDER, transform=test_transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    results = []

    print(f"Начинаю обработку {len(dataset)} файлов...")
    with torch.no_grad():
        for images, genders, names in loader:
            images = images.to(DEVICE)
            genders = genders.to(DEVICE)

            outputs = model(images, genders)

            for i in range(len(names)):
                age_months = outputs[i].item()
                g_val = genders[i].item()
                results.append({
                    "Файл": names[i],
                    "Пол (из имени)": "Мальчик" if g_val == 1 else "Девочка",
                    "Возраст (мес)": round(age_months, 1),
                    "Возраст (лет)": round(age_months / 12, 1)
                })

    df = pd.DataFrame(results)
    print("\n" + "=" * 50)
    print("ФИНАЛЬНЫЕ ПРЕДСКАЗАНИЯ")
    print("=" * 50)
    print(df.to_string(index=False))

    df.to_csv('predictions_gender_test.csv', index=False)
    print(f"\nРезультаты сохранены в predictions_gender_test.csv")


if __name__ == "__main__":
    run_batch_inference()