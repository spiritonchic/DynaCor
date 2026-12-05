import os
import argparse
import numpy as np
import torch
from PIL import Image
from medmnist import BloodMNIST
from torchvision.datasets import ImageFolder
from datasets.utils_data import noisify, noisify_instance_images

# --- Настройки ---
DATA_DIR = "./data"
ROOT_DIR = os.path.join(DATA_DIR, "bloodmnist", "BloodMNIST_clean")
NOISE_RATE = 0.2
NUM_CLASSES = 8
OUT_PT_PATH = os.path.join(DATA_DIR, "bloodmnist", "bloodmnist_noisy.pt")

def save_split_to_folder(dataset, split_name):
    split_dir = os.path.join(ROOT_DIR, split_name)
    existing = sum(
        filename.lower().endswith(".png")
        for _, _, filenames in os.walk(split_dir)
        for filename in filenames
    )
    if existing == len(dataset):
        print(f"Набор {split_name} уже подготовлен ({existing} изображений), пропускаю сохранение.")
        return

    print(f"Сохранение {split_name} набора...")
    for idx in range(len(dataset)):
        img, label = dataset[idx]
        label_str = str(label[0] if isinstance(label, np.ndarray) else label)
        class_dir = os.path.join(ROOT_DIR, split_name, label_str)
        os.makedirs(class_dir, exist_ok=True)

        # --- ИСПРАВЛЕНИЕ: проверяем, что уже является PIL.Image ---
        if isinstance(img, Image.Image):
            img_pil = img
        else:
            img_pil = Image.fromarray(img)

        # BloodMNIST — это RGB, но на всякий случай приводим к 3 каналам
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')

        img_pil.save(os.path.join(class_dir, f'{idx:06d}.png'))

def main():
    global DATA_DIR, ROOT_DIR, OUT_PT_PATH

    parser = argparse.ArgumentParser(description="Загрузить и подготовить BloodMNIST с выбранным типом шума")
    parser.add_argument("--noise-rate", type=float, default=NOISE_RATE)
    parser.add_argument("--noise-type", choices=("sym", "instance"), default="sym")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default=DATA_DIR)
    args = parser.parse_args()

    if not 0 <= args.noise_rate < 1:
        parser.error("--noise-rate должен быть в диапазоне [0, 1)")

    DATA_DIR = args.data_dir
    ROOT_DIR = os.path.join(DATA_DIR, "bloodmnist", "BloodMNIST_clean")
    OUT_PT_PATH = os.path.join(DATA_DIR, "bloodmnist", "bloodmnist_noisy.pt")

    print("Загрузка BloodMNIST (224x224)...")
    train_ds = BloodMNIST(split='train', download=True, root=DATA_DIR, size=224)
    val_ds = BloodMNIST(split='val', download=True, root=DATA_DIR, size=224)
    test_ds = BloodMNIST(split='test', download=True, root=DATA_DIR, size=224)

    save_split_to_folder(train_ds, 'train')
    save_split_to_folder(val_ds, 'val')
    save_split_to_folder(test_ds, 'test')

    from torchvision.datasets import ImageFolder

    print("Чтение меток в порядке ImageFolder...")
    train_folder = ImageFolder(root=os.path.join(ROOT_DIR, 'train'))
    clean_labels = np.asarray(train_folder.targets, dtype=np.int64)

    if args.noise_rate == 0:
        noisy_labels, actual_rate = clean_labels.copy(), 0.0
    elif args.noise_type == "instance":
        noisy_labels, actual_rate = noisify_instance_images(
            [path for path, _ in train_folder.samples], clean_labels,
            args.noise_rate, NUM_CLASSES, random_state=args.seed,
        )
    else:
        noisy_labels, actual_rate = noisify(
            NUM_CLASSES,
            clean_labels.tolist(),
            noise_type="sym",
            noise_rate=args.noise_rate,
            random_state=args.seed,
        )
    torch.save({
        # Primitive lists load with PyTorch's safe weights_only=True default.
        "clean_label": clean_labels.tolist(),
        f"{args.noise_type}_label": np.asarray(noisy_labels, dtype=np.int64).tolist(),
        "noise_type": args.noise_type,
        "noise_rate": float(args.noise_rate),
        "actual_noise_rate": float(actual_rate),
        "seed": int(args.seed),
    }, OUT_PT_PATH)
    noise_name = "IDN" if args.noise_type == "instance" else "симметричный шум"
    print(f"{noise_name}: задано {args.noise_rate:.2%}, фактически {actual_rate:.2%}")
    print(f"Метки сохранены в {OUT_PT_PATH}")


if __name__ == "__main__":
    main()
