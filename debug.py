import torch
import numpy as np
from torch.utils.data import DataLoader
from datasets.bloodmnist import bloodmnist_dataset_noisy  # или bloodmnist_dataset_noisy


def main():
    print("=== ЗАГРУЗКА ДАТАСЕТА ===")
    ds = bloodmnist_dataset_noisy(
        dataset='bloodmnist',
        root_dir='../data',
        mode='train',
        transform={'train': 'transform_blood_weak', 'test': 'transform_blood_none'},
        noise_type='human_worst',
        noise_file='../data/bloodmnist/bloodmnist_noisy.pt',
        cor_rate=0
    )

    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0)
    imgs, labels, indices = next(iter(loader))

    print("\n=== ПРОВЕРКА ДАННЫХ ===")
    print(f"Форма картинок: {imgs.shape} (должно быть [64, 3, 32, 32])")
    print(f"Мин/Макс пикселей: {imgs.min():.2f} / {imgs.max():.2f} (должно быть около -2.5 / 2.5)")
    print(f"Форма меток: {labels.shape}")
    print(f"Уникальные классы в батче: {torch.unique(labels).tolist()}")
    print(f"Пример первых 10 меток: {labels[:10].tolist()}")

    print("\n=== ТЕСТ НА ПЕРЕОБУЧЕНИЕ 1 БАТЧА ===")
    from models import ResNet34
    model = ResNet34(8).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = torch.nn.CrossEntropyLoss()

    imgs, labels = imgs.cuda(), labels.cuda()

    for epoch in range(30):
        model.train()
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            model.eval()
            _, pred = out.max(1)
            acc = (pred == labels).float().mean()
            print(f"Эпоха {epoch + 1:2d} | Loss: {loss.item():.4f} | Acc на батче: {acc.item() * 100:.1f}%")


if __name__ == "__main__":
    main()