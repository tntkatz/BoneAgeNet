import os

import torch
import torch.nn as nn
import torch.optim as optim
import boneAgeNet as ban
from datasetLoader import train_loader
def train():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ban.BoneAgeNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    epochs = 10

    if os.path.exists('bone_age_model_checkpoint.pth'):
        model.load_state_dict(torch.load('bone_age_model_checkpoint.pth'))
        print("--- Продолжаем обучение с текущего чекпоинта ---")

    for epoch in range(epochs):
        running_loss = 0.0

        for i, (images, genders, labels) in enumerate(train_loader):
            images = images.to(device)
            genders = genders.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, genders)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if i % 50 == 49:
                avg_loss = running_loss / 50
                print(f"Эпоха {epoch + 1}, Пачка {i + 1}/375, Средняя ошибка: {avg_loss:.2f}")
                torch.save(model.state_dict(), 'bone_age_model_checkpoint.pth')
                running_loss = 0.0

if __name__ == '__main__':
    train()