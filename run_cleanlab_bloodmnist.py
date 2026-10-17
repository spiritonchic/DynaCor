import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import transforms, datasets
from sklearn.model_selection import StratifiedKFold
from cleanlab.filter import find_label_issues
from sklearn.metrics import f1_score
from PIL import Image

# Импортируем модель ResNet34 из вашего репозитория
from models import ResNet34

# --- Конфигурация ---
DATASET_DIR = "../data/bloodmnist/BloodMNIST_clean/train"
LABEL_FILE_PATH = "../data/bloodmnist/bloodmnist_noisy.pt"

N_SPLITS = 5
BATCH_SIZE = 64
NUM_EPOCHS = 15
LR = 0.01
NUM_CLASSES = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Трансформации (как в DynaCor, ресайз до 32x32)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class NoisyDataset(Dataset):
    """Обертка для подмены чистых меток на шумные"""

    def __init__(self, base_dataset, noisy_labels):
        self.base_dataset = base_dataset
        self.noisy_labels = noisy_labels

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx]
        return img, self.noisy_labels[idx], idx


def train_model(model, loader, optimizer, criterion):
    model.train()
    for features, labels, _ in loader:
        features, labels = features.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()


def get_predictions(model, loader):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for features, _, _ in loader:
            features = features.to(DEVICE)
            outputs = model(features)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def main():
    print("Загрузка данных...")
    # 1. Загружаем базовый датасет (сортирует папки по алфавиту: 0, 1, ..., 7)
    base_dataset = datasets.ImageFolder(root=DATASET_DIR, transform=transform)

    # 2. Загружаем шумные метки и чистые метки
    label_data = torch.load(LABEL_FILE_PATH, map_location="cpu")
    noisy_labels = np.array(label_data['worse_label'])
    clean_labels = np.array(label_data['clean_label'])

    assert len(base_dataset) == len(noisy_labels), "Количество картинок и меток не совпадает!"

    # 3. Создаем датасет с шумными метками
    dataset = NoisyDataset(base_dataset, noisy_labels)
    print(f"Всего примеров: {len(dataset)}")

    # 4. Кросс-валидация
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof_pred_probs = np.zeros((len(dataset), NUM_CLASSES))

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(dataset)), noisy_labels)):
        print(f"\n--- Фолд {fold + 1}/{N_SPLITS} ---")

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        model = ResNet34(NUM_CLASSES).to(DEVICE)
        optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(NUM_EPOCHS):
            train_model(model, train_loader, optimizer, criterion)
            if (epoch + 1) % 5 == 0:
                print(f"  Эпоха {epoch + 1}/{NUM_EPOCHS} завершена")

        # Получаем вероятности на валидации
        fold_probs = get_predictions(model, val_loader)
        oof_pred_probs[val_idx] = fold_probs

    # 5. Cleanlab
    print("\n--- Поиск ошибок с помощью cleanlab ---")
    ranked_label_issues = find_label_issues(
        labels=noisy_labels,
        pred_probs=oof_pred_probs,
        return_indices_ranked_by='self_confidence',
    )

    print(f"Найдено потенциальных ошибок: {len(ranked_label_issues)}")

    # 6. Оценка F1
    is_noisy_true = (noisy_labels != clean_labels)
    print(f"Истинное количество шумных примеров: {is_noisy_true.sum()}")

    is_noisy_pred = np.zeros(len(noisy_labels), dtype=bool)
    is_noisy_pred[ranked_label_issues] = True

    f1 = f1_score(is_noisy_true, is_noisy_pred)
    print(f"\n{'=' * 50}")
    print(f"F1-score для детекции шума (cleanlab + ResNet34): {f1:.4f}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()