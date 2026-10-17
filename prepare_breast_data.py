"""
prepare_breast_data.py
======================
Подготовка датасета breast_cancer_us (УЗИ молочной железы, 3 класса:
benign / malignant / normal) для DynaCor.

Сохраняет:
    ./prepared/
        ├── split.json              — индексы train/val/test + классы
        ├── breast_us_human.pt      — метки в стиле CIFAR-N (.pt)
        ├── meta.json               — параметры (seed, noise_rate, ...)
        └── presets_breast_us.json  — готовый preset для presets.json DynaCor

Использование:
    python prepare_breast_data.py
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from collections import Counter


# ─────────────────────────────────────────────────────────
# 0. Конфиг
# ─────────────────────────────────────────────────────────
DATASET_ROOT = "./breast_cancer_us"
OUT_DIR      = "./prepared"

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

SEED       = 42
VAL_RATIO  = 0.15
TEST_RATIO = 0.15
NOISE_RATE = 0.4

# Сколько потоков использовать в DataLoader
NUM_WORKERS = 0     # на Windows оставьте 0
BATCH_SIZE  = 32


# ─────────────────────────────────────────────────────────
# 1. Трансформации (адаптированы под УЗИ-изображения)
# ─────────────────────────────────────────────────────────
# ВАЖНО: для медицинских изображений избегаем агрессивных аугментаций
# (вертикальные/горизонтальные отражения могут менять клинический смысл).

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ─────────────────────────────────────────────────────────
# 2. Загрузка + стратифицированное разбиение
# ─────────────────────────────────────────────────────────
def load_breast_datasets(root, val_ratio=VAL_RATIO,
                         test_ratio=TEST_RATIO, seed=SEED):
    """
    Возвращает train_ds, val_ds, test_ds, classes, split_dict.
    Классы сортируются алфавитно (ImageFolder):
        например: ['benign', 'malignant', 'normal'] → 0, 1, 2
    """
    img_root = os.path.join(root, "images")
    if not os.path.isdir(img_root):
        img_root = root  # fallback, если картинки лежат прямо в root

    full_ds = datasets.ImageFolder(root=img_root, transform=train_transform)

    print(f"[INFO] Путь к изображениям: {img_root}")
    print(f"[INFO] Классы (алфавитно): {full_ds.classes}")
    print(f"[INFO] Всего изображений:   {len(full_ds)}")

    targets = np.array(full_ds.targets)
    print(f"[INFO] Распределение:       {dict(Counter(targets))}")

    # Проверка: у каждого класса должно быть достаточно примеров
    min_count = min(Counter(targets).values())
    if min_count < 3:
        print(f"[WARN] Минимальный класс содержит всего {min_count} "
              f"примеров — разделение может упасть.")

    idx_all = np.arange(len(targets))
    idx_train, idx_tmp = train_test_split(
        idx_all,
        test_size=val_ratio + test_ratio,
        stratify=targets,
        random_state=seed,
    )
    val_share = val_ratio / (val_ratio + test_ratio)
    idx_val, idx_test = train_test_split(
        idx_tmp,
        test_size=(1 - val_share),
        stratify=targets[idx_tmp],
        random_state=seed,
    )

    # Отдельный датасет с eval-трансформациями
    eval_ds = datasets.ImageFolder(root=img_root, transform=eval_transform)

    train_ds = Subset(full_ds, idx_train)
    val_ds   = Subset(eval_ds, idx_val)
    test_ds  = Subset(eval_ds, idx_test)

    print(f"[INFO] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    split = {
        "train": idx_train.tolist(),
        "val":   idx_val.tolist(),
        "test":  idx_test.tolist(),
    }
    return train_ds, val_ds, test_ds, full_ds.classes, split


def make_loaders(train_ds, val_ds, test_ds,
                 batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────
# 3. Внесение синтетического шума (для N классов)
# ─────────────────────────────────────────────────────────
def _symmetric_noise(labels, rate, num_classes, rng):
    """
    Symmetric noise: каждая выбранная метка заменяется на равномерно
    случайный ДРУГОЙ класс.
    """
    noisy = labels.copy()
    n = len(noisy)
    n_noisy = int(n * rate)
    if n_noisy == 0:
        return noisy

    idx = rng.choice(n, n_noisy, replace=False)
    for i in idx:
        candidates = [c for c in range(num_classes) if c != labels[i]]
        noisy[i] = rng.choice(candidates)
    return noisy


def inject_symmetric_noise(dataset, noise_rate=NOISE_RATE,
                           num_classes=3, seed=SEED):
    """
    Возвращает:
        noisy_labels (np.array) — метки с шумом (для обучения)
        clean_labels (np.array) — истинные метки (для оценки)
    """
    rng = np.random.RandomState(seed)

    if isinstance(dataset, Subset):
        base_targets = np.array(dataset.dataset.targets)[dataset.indices]
    else:
        base_targets = np.array(dataset.targets)

    noisy = _symmetric_noise(base_targets, noise_rate, num_classes, rng)

    print(f"[INFO] Внесено {int(len(noisy) * noise_rate)} шумных меток "
          f"({noise_rate*100:.0f}%)")
    print(f"[INFO] Совпадение noisy/clean: {(noisy == base_targets).mean():.3f}")
    return noisy, base_targets


# ─────────────────────────────────────────────────────────
# 4. Сохранение результатов
# ─────────────────────────────────────────────────────────
def save_prepared(out_dir, split, noisy, clean, classes, meta):
    os.makedirs(out_dir, exist_ok=True)
    num_classes = len(classes)

    # --- 4.1. Разбиение ---
    split_path = os.path.join(out_dir, "split.json")
    with open(split_path, "w") as f:
        json.dump(split, f, indent=2)
    print(f"[SAVE] {split_path}")

    # --- 4.2. Метки в стиле CIFAR-N ---
    human_labels = {
        "clean_label":   clean.astype(np.int64),
        "aggre_label":   clean.astype(np.int64),   # у нас нет «мнений экспертов»
        "worse_label":   _symmetric_noise(
            clean, 0.4, num_classes, np.random.RandomState(meta["seed"] + 1)
        ).astype(np.int64),
        "random_label1": _symmetric_noise(
            clean, 0.2, num_classes, np.random.RandomState(meta["seed"] + 2)
        ).astype(np.int64),
        "random_label2": _symmetric_noise(
            clean, 0.3, num_classes, np.random.RandomState(meta["seed"] + 3)
        ).astype(np.int64),
        "random_label3": _symmetric_noise(
            clean, 0.4, num_classes, np.random.RandomState(meta["seed"] + 4)
        ).astype(np.int64),
    }
    pt_path = os.path.join(out_dir, "breast_us_human.pt")
    torch.save(human_labels, pt_path)
    print(f"[SAVE] {pt_path}")

    # --- 4.3. Метаданные ---
    meta = dict(meta)
    meta["classes"]     = classes
    meta["num_classes"] = num_classes
    meta["class_to_idx"] = {c: i for i, c in enumerate(classes)}
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVE] {meta_path}")

    # --- 4.4. Preset для DynaCor в стиле CIFAR-10 ---
    preset = {
        "breast_us": {
            "num_classes": num_classes,
            "label_file_path": "../data/breast_us/breast_us_human.pt",

            "configs": {
                "resnet": {
                    "transforms": {
                        "train": "transform_breast_weak",
                        "cor":   "transform_breast_weak",
                        "test":  "transform_breast_none"
                    },
                    "num_epochs": 100,
                    "lr": 0.01,
                    "lr_scheduler": "multi",
                    "resent_crop_size": 32
                },
                "clip": {
                    "transforms": {
                        "train": "transform_clip_none",
                        "cor":   "transform_clip_flip",
                        "test":  "transform_clip_none"
                    },
                    "num_epochs": 20,
                    "lr": 0.02,
                    "lr_scheduler": "cosine"
                }
            }
        }
    }
    preset_path = os.path.join(out_dir, "presets_breast_us.json")
    with open(preset_path, "w") as f:
        json.dump(preset, f, indent=2)
    print(f"[SAVE] {preset_path}")


# ─────────────────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" ПОДГОТОВКА breast_cancer_us ДЛЯ DynaCor")
    print("=" * 60)

    train_ds, val_ds, test_ds, classes, split = load_breast_datasets(
        DATASET_ROOT
    )
    num_classes = len(classes)

    print(f"\n[INFO] Порядок индексов классов:")
    for i, c in enumerate(classes):
        print(f"        {i} → {c}")

    # --- Шум ---
    noisy, clean = inject_symmetric_noise(
        train_ds, noise_rate=NOISE_RATE,
        num_classes=num_classes, seed=SEED,
    )

    # --- Метаданные ---
    meta = {
        "seed":       SEED,
        "val_ratio":  VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "noise_rate": NOISE_RATE,
        "noise_type": "symmetric",
        "img_size":   IMG_SIZE,
        "mean":       MEAN,
        "std":        STD,
        "sizes": {
            "train": len(train_ds),
            "val":   len(val_ds),
            "test":  len(test_ds),
        },
    }

    # --- Сохранение ---
    print("\n" + "=" * 60)
    print(" СОХРАНЕНИЕ")
    print("=" * 60)
    save_prepared(OUT_DIR, split, noisy, clean, classes, meta)

    # --- Быстрая проверка батча ---
    print("\n" + "=" * 60)
    print(" ПРОВЕРКА БАТЧА")
    print("=" * 60)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds
    )
    imgs, labels = next(iter(train_loader))
    print(f"[CHECK] imgs.shape   = {tuple(imgs.shape)}")
    print(f"[CHECK] labels.shape = {tuple(labels.shape)}")
    print(f"[CHECK] label range  = {labels.min().item()}..{labels.max().item()}")
    print(f"[CHECK] imgs mean/std= {imgs.mean():.3f} / {imgs.std():.3f}")

    print("\n" + "=" * 60)
    print(" ГОТОВО.")
    print("=" * 60)