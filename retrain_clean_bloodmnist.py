import os
import pickle
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision.datasets import ImageFolder
from torchvision import transforms
from models import ResNet34, MLP
from torchvision.models import resnet50 as torchvision_resnet50

# --- Настройки по умолчанию ---
DATASET = "bloodmnist"
MASK_PATH = f"./results/dynacor_mask_{DATASET}_resnet50.npy"
NUM_CLASSES = 8  # BloodMNIST имеет 8 классов
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Словарь для правильных путей к папкам (с учетом регистра)
DATASET_DIRS = {
    "pathmnist": "PathMNIST_clean",
    "bloodmnist": "BloodMNIST_clean",
    "dermamnist": "DermaMNIST_clean",
    "drtid": "DRTiD_clean",
}
DATASET_CLASSES = {"bloodmnist": 8, "dermamnist": 7, "pathmnist": 9, "drtid": 5}
DATASET_IMAGE_SIZE = {"bloodmnist": 224, "dermamnist": 224, "pathmnist": 224, "drtid": 512}
MEDMNIST_NOISE_FILES = {
    "bloodmnist": "bloodmnist_noisy.pt",
    "dermamnist": "dermamnist_noisy.pt",
}


def load_medmnist_noisy_targets(dataset, clean_targets, expected_noise_type=None):
    """Load synthetic noisy train targets and verify ImageFolder ordering."""
    label_path = os.path.join("./data", dataset, MEDMNIST_NOISE_FILES[dataset])
    if not os.path.isfile(label_path):
        raise FileNotFoundError(
            f"Не найден файл шумных меток {label_path}. Сначала запусти prepare_{dataset}.py."
        )
    labels = torch.load(label_path, map_location="cpu", weights_only=True)
    clean = np.asarray(labels["clean_label"], dtype=np.int64)
    actual_clean = np.asarray(clean_targets, dtype=np.int64)
    if not np.array_equal(clean, actual_clean):
        raise ValueError(
            f"Чистые метки из {label_path} не совпадают с порядком train ImageFolder. "
            "Повторно подготовь датасет."
        )

    noise_type = labels.get("noise_type", "sym")
    if expected_noise_type is not None and noise_type != expected_noise_type:
        raise ValueError(
            f"В файле подготовлен noise_type={noise_type}, а запрошен "
            f"{expected_noise_type}. Повторно запусти подготовку с нужным --noise-type."
        )
    key = f"{noise_type}_label"
    if key not in labels:
        raise KeyError(f"В {label_path} отсутствует ключ {key!r}")
    noisy = np.asarray(labels[key], dtype=np.int64)
    if noisy.shape != clean.shape:
        raise ValueError(f"Размер {key} не совпадает с clean_label в {label_path}")
    if np.any((noisy < 0) | (noisy >= len(np.unique(clean)))):
        raise ValueError(f"В {key} есть метки вне диапазона классов")

    actual_rate = float(np.mean(noisy != clean))
    print(
        f"   Train targets: {noise_type} labels из {label_path}; "
        f"фактическая доля шума {actual_rate:.2%}"
    )
    return noisy


def replace_imagefolder_targets(dataset, targets):
    """Keep file order fixed and replace only training targets with noisy labels."""
    if len(dataset.samples) != len(targets):
        raise ValueError("Число noisy targets не совпадает с числом train изображений")
    dataset.samples = [(path, int(targets[i])) for i, (path, _) in enumerate(dataset.samples)]
    dataset.imgs = dataset.samples
    dataset.targets = [int(target) for target in targets]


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
    num_classes = DATASET_CLASSES.get(args.dataset, NUM_CLASSES)
    if args.no_filter:
        print("1. Режим без фильтрации: обучаемся на всех train-примерах.")
        mask = None
    else:
        print(f"1. Загрузка маски шума из {args.mask_path}...")
        if not os.path.exists(args.mask_path):
            raise FileNotFoundError(f"Маска не найдена: {args.mask_path}. Сначала запустите DynaCor!")
        mask = np.load(args.mask_path)
    clean_dir_name = DATASET_DIRS.get(args.dataset, args.dataset.capitalize() + "_clean")

    # Отрезаем испорченные копии (cor), если они есть в маске
    is_resnet = args.net in ('resnet34', 'resnet50')
    if is_resnet:
        data_root = f"./data/{args.dataset}/{clean_dir_name}"
        orig_len = len(ImageFolder(os.path.join(data_root, "train")))
    else:
        clip_path = f"./data_rep/{args.dataset}/clip/none_flip.pth"
        with open(clip_path, 'rb') as f:
            orig_len = len(pickle.load(f)['train'][1])

    print(f"   Исходный размер датасета: {orig_len}")
    if args.no_filter:
        clean_indices = np.arange(orig_len)
        print(f"   Фильтрация отключена; для обучения: все {orig_len} train-примеров.")
    else:
        if len(mask) > orig_len:
            print(f"   Маска была длиннее ({len(mask)}). Обрезаем до оригиналов...")
            mask = mask[:orig_len]

        clean_indices = np.where(mask == 0)[0]
        print(f"   DynaCor отфильтровал {mask.sum()} шумных меток.")
        print(f"   Осталось для обучения: {len(clean_indices)} из {len(mask)} картинок.")

    if is_resnet:
        print("\n2. Подготовка данных из папок (ResNet)...")
        data_root = f"./data/{args.dataset}/{clean_dir_name}"

        # ВАЖНО: Теперь картинки 224x224, меняем Resize!
        mean = (0.372487, 0.217266, 0.119367) if args.dataset == 'drtid' else (0.485, 0.456, 0.406)
        std = (0.281526, 0.179457, 0.109162) if args.dataset == 'drtid' else (0.229, 0.224, 0.225)
        transform = transforms.Compose([
            transforms.Resize((DATASET_IMAGE_SIZE.get(args.dataset, 224),) * 2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        train_ds_full = ImageFolder(os.path.join(data_root, "train"), transform=transform)
        val_ds = ImageFolder(os.path.join(data_root, "val"), transform=transform)
        test_ds = ImageFolder(os.path.join(data_root, "test"), transform=transform)

        if args.dataset in MEDMNIST_NOISE_FILES:
            noisy_targets = load_medmnist_noisy_targets(
                args.dataset, train_ds_full.targets, args.noise_type
            )
            replace_imagefolder_targets(train_ds_full, noisy_targets)

        train_ds = Subset(train_ds_full, clean_indices)
        if args.net == 'resnet50':
            model = torchvision_resnet50(weights=None, num_classes=num_classes).to(DEVICE)
        else:
            model = ResNet34(num_classes).to(DEVICE)

    elif args.net == 'clip':
        print("\n2. Подготовка CLIP-фич...")
        clip_path = f"./data_rep/{args.dataset}/clip/none_flip.pth"
        with open(clip_path, 'rb') as f:
            reps = pickle.load(f)

        train_feats = reps['train'][0]
        train_labels = np.array(reps['train'][1])
        if args.dataset in MEDMNIST_NOISE_FILES:
            train_labels = load_medmnist_noisy_targets(
                args.dataset, train_labels, args.noise_type
            )
        test_feats = reps['test'][0]
        test_labels = np.array(reps['test'][1])

        train_ds_full = FeatureDataset(train_feats, train_labels)
        test_ds = FeatureDataset(test_feats, test_labels)

        train_ds = Subset(train_ds_full, clean_indices)
        model = MLP([512, 512], num_classes).to(DEVICE)
    else:
        raise ValueError("Неизвестная сеть. Выберите 'resnet' или 'clip'.")

    eval_batch_size = (
        args.eval_batch_size if args.eval_batch_size is not None else args.batch_size
    )

    train_loader = DataLoader(train_ds, batch_size=eval_batch_size, shuffle=True, num_workers=args.num_workers)
    if is_resnet:
        val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"\n3. Обучение {args.net.upper()} на {len(train_ds)} отфильтрованных примерах (Eval batch size: {eval_batch_size})...")
    print(f"{'=' * 60}")

    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    if args.net == 'clip':
        optimizer = optim.Adam(model.parameters(), lr=0.001)

    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    best_state = None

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

        # Выбираем checkpoint по validation; test используем только один раз в конце.
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            eval_loader = val_loader if is_resnet else test_loader
            for imgs, labels in eval_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                _, pred = model(imgs).max(1)
                total += labels.size(0)
                correct += (pred == labels).sum().item()

        val_acc = 100 * correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if is_resnet:
                best_state = copy.deepcopy(model.state_dict())

        print(
            f"Эпоха {epoch + 1:02d}/{args.epochs} | Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% (Best: {best_val_acc:.2f}%)")

    if is_resnet and best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    test_targets, test_predictions = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            pred = model(imgs.to(DEVICE)).argmax(dim=1).cpu()
            test_targets.extend(labels.numpy().tolist())
            test_predictions.extend(pred.numpy().tolist())
    test_acc = 100 * np.mean(np.asarray(test_targets) == np.asarray(test_predictions))
    from sklearn.metrics import balanced_accuracy_score, f1_score
    test_balanced_acc = 100 * balanced_accuracy_score(test_targets, test_predictions)
    test_macro_f1 = 100 * f1_score(test_targets, test_predictions, average="macro", zero_division=0)

    print(f"{'=' * 60}")
    print(f"Лучшая точность на validation: {best_val_acc:.2f}%")
    train_scope = "полном train без фильтрации" if args.no_filter else "отфильтрованном train"
    print(f"ИТОГ: Test accuracy ({args.net.upper()}) на {train_scope}: {test_acc:.2f}%")
    print(f"Test balanced accuracy: {test_balanced_acc:.2f}%")
    print(f"Test macro-F1: {test_macro_f1:.2f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=str, default='resnet50', choices=['resnet34', 'resnet50', 'clip'], help='Какую модель обучать')
    parser.add_argument('--dataset', type=str, default='bloodmnist', help='Название датасета')
    parser.add_argument('--mask_path', type=str, default=None, help='Путь к маске шума')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--eval-batch-size', type=int, default=None,
                        help='Batch size for final train/validation/test; defaults to --batch_size')
    parser.add_argument('--epochs', type=int, default=30, help='Количество эпох')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--no-filter', action='store_true',
                        help='Обучать итоговую модель на всех train-примерах, не загружая маску')
    parser.add_argument('--noise-type', choices=['sym', 'instance'], default=None,
                        help='Проверить ожидаемый тип шумных train-меток для BloodMNIST/DermaMNIST')
    args = parser.parse_args()

    if args.batch_size < 1 or (args.eval_batch_size is not None and args.eval_batch_size < 1):
        parser.error('batch sizes must be positive')

    if args.mask_path is None:
        args.mask_path = f"./results/dynacor_mask_{args.dataset}_{args.net}.npy"

    main(args)
