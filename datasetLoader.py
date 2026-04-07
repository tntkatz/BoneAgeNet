import torch
from torchvision import transforms
import pandas as pd
import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image

data_transforms = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])

class BoneDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_id = self.data.iloc[idx]['id']
        img_path = os.path.join(self.img_dir, f"{img_id}.png")

        image = Image.open(img_path).convert('L')

        label = self.data.iloc[idx]['boneage']
        label = torch.tensor([label], dtype=torch.float32)

        gender = self.data.iloc[idx]['male']
        gender = torch.tensor([float(gender)], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, gender, label

train_dataset = BoneDataset(
    csv_file='boneage-training-dataset.csv',
    img_dir='boneage-training-dataset/',
    transform=data_transforms
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=8,
    pin_memory=True
)
