import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision.datasets import ImageFolder
from torchvision import transforms
from models import ResNet34, MLP

# --- Настройки по умолчанию ---
DATASET = "bloodmnist"
MASK_PATH = f"./results/dynacor_mask_{DATASET}_resnet34.npy"
NUM_CLASSES = 8  # BloodMNIST имеет 8 классов
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Словарь для правильных путей к папкам (с учетом регистра)
DATASET_DIRS = {
    "pathmnist": "PathMNIST_clean",
    "bloodmnist": "BloodMNIST_clean"
}


# Класс-обертка для CLIP-фич
class FeatureDataset(Dataset):
    def __init__(self, feats, labels):
        self.feats = torch.tensor(feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.feats[idx], self.labels[idx]


def main(args):
    print(f"1. Загрузка маски шума из {args.mask_path}...")
    if not os.path.exists(args.mask_path):
        raise FileNotFoundError(f"Маска не найдена: {args.mask_path}. Сначала запустите DynaCor!")

    mask = np.load(args.mask_path)
    clean_dir_name = DATASET_DIRS.get(args.dataset, args.dataset.capitalize() + "_clean")

    # Отрезаем испорченные копии (cor), если они есть в маске
    if args.net == 'resnet':
        data_root = f"./data/{args.dataset}/{clean_dir_name}"
        orig_len = len(ImageFolder(os.path.join(data_root, "train")))
    else:
        clip_path = f"./data_rep/{args.dataset}/clip/none_flip.pth"
        with open(clip_path, 'rb') as f:
            orig_len = len(pickle.load(f)['train'][1])

    print(f"   Исходный размер датасета: {orig_len}")
    if len(mask) > orig_len:
        print(f"   Маска была длиннее ({len(mask)}). Обрезаем до оригиналов...")
        mask = mask[:orig_len]

    clean_indices = np.where(mask == 0)[0]
    print(f"   DynaCor отфильтровал {mask.sum()} шумных меток.")
    print(f"   Осталось для обучения: {len(clean_indices)} из {len(mask)} картинок.")

    if args.net == 'resnet':
        print("\n2. Подготовка данных из папок (ResNet)...")
        data_root = f"./data/{args.dataset}/{clean_dir_name}"

        # ВАЖНО: Теперь картинки 224x224, меняем Resize!
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        train_ds_full = ImageFolder(os.path.join(data_root, "train"), transform=transform)
        test_ds = ImageFolder(os.path.join(data_root, "test"), transform=transform)

        train_ds = Subset(train_ds_full, clean_indices)
        model = ResNet34(NUM_CLASSES).to(DEVICE)

    elif args.net == 'clip':
        print("\n2. Подготовка CLIP-фич...")
        clip_path = f"./data_rep/{args.dataset}/clip/none_flip.pth"
        with open(clip_path, 'rb') as f:
            reps = pickle.load(f)

        train_feats = reps['train'][0]
        train_labels = np.array(reps['train'][1])
        test_feats = reps['test'][0]
        test_labels = np.array(reps['test'][1])

        train_ds_full = FeatureDataset(train_feats, train_labels)
        test_ds = FeatureDataset(test_feats, test_labels)

        train_ds = Subset(train_ds_full, clean_indices)
        model = MLP([512, 512], NUM_CLASSES).to(DEVICE)
    else:
        raise ValueError("Неизвестная сеть. Выберите 'resnet' или 'clip'.")

    # Для 224x224 на 6 ГБ VRAM batch_size=16 безопаснее, чем 128
    safe_batch_size = min(args.batch_size, 16) if args.net == 'resnet' else args.batch_size

    train_loader = DataLoader(train_ds, batch_size=safe_batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=safe_batch_size, shuffle=False, num_workers=4)

    print(f"\n3. Обучение {args.net.upper()} на {len(train_ds)} очищенных примерах (Batch Size: {safe_batch_size})...")
    print(f"{'=' * 60}")

    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    if args.net == 'clip':
        optimizer = optim.Adam(model.parameters(), lr=0.001)

    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0

    for epoch in range(args.epochs):
        # === ТРЕНИРОВКА ===
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        scheduler.step()
        train_loss = train_loss / len(train_ds)

        # === ТЕСТИРОВАНИЕ ===
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                _, pred = model(imgs).max(1)
                total += labels.size(0)
                correct += (pred == labels).sum().item()

        test_acc = 100 * correct / total
        if test_acc > best_acc:
            best_acc = test_acc

        print(
            f"Эпоха {epoch + 1:02d}/{args.epochs} | Loss: {train_loss:.4f} | Test Acc: {test_acc:.2f}% (Best: {best_acc:.2f}%)")

    print(f"{'=' * 60}")
    print(f"ИТОГ: Максимальная точность ({args.net.upper()}) на чистом тесте: {best_acc:.2f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=str, default='resnet', choices=['resnet', 'clip'], help='Какую модель обучать')
    parser.add_argument('--dataset', type=str, default='bloodmnist', help='Название датасета')
    parser.add_argument('--mask_path', type=str, default=None, help='Путь к маске шума')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Количество эпох')
    args = parser.parse_args()

    if args.mask_path is None:
        args.mask_path = f"./results/dynacor_mask_{args.dataset}_resnet34.npy"

    main(args)