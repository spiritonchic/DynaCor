"""Download DermaMNIST at 224 px and create reproducible noisy train labels."""

import argparse
import os

import numpy as np
import torch
from PIL import Image
from medmnist import DermaMNIST
from torchvision.datasets import ImageFolder

from datasets.utils_data import noisify, noisify_instance_images


def save_split(dataset, output_root, split):
    split_root = os.path.join(output_root, split)
    existing = sum(
        name.lower().endswith(".png")
        for _, _, files in os.walk(split_root)
        for name in files
    )
    if existing == len(dataset):
        print(f"{split}: уже подготовлен ({existing} изображений)")
        return

    print(f"Сохранение {split}: {len(dataset)} изображений")
    for index in range(len(dataset)):
        image, label = dataset[index]
        label = int(np.asarray(label).reshape(-1)[0])
        image = image if isinstance(image, Image.Image) else Image.fromarray(image)
        class_root = os.path.join(split_root, str(label))
        os.makedirs(class_root, exist_ok=True)
        image.convert("RGB").save(os.path.join(class_root, f"{index:06d}.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-rate", type=float, default=0.2)
    parser.add_argument("--noise-type", choices=("sym", "instance"), default="sym")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()
    if not 0 <= args.noise_rate < 1:
        parser.error("--noise-rate должен быть в диапазоне [0, 1)")

    dataset_root = os.path.join(args.data_dir, "dermamnist")
    output_root = os.path.join(dataset_root, "DermaMNIST_clean")
    os.makedirs(dataset_root, exist_ok=True)
    print("Загрузка DermaMNIST (224x224)...")
    splits = {
        split: DermaMNIST(split=split, download=True, root=args.data_dir, size=224)
        for split in ("train", "val", "test")
    }
    for split, dataset in splits.items():
        save_split(dataset, output_root, split)

    train_folder = ImageFolder(os.path.join(output_root, "train"))
    if train_folder.classes != [str(i) for i in range(7)]:
        raise RuntimeError(f"Ожидались классы 0..6, получены {train_folder.classes}")
    clean = np.asarray(train_folder.targets, dtype=np.int64)
    if args.noise_rate:
        if args.noise_type == "instance":
            noisy, actual_rate = noisify_instance_images(
                [path for path, _ in train_folder.samples], clean,
                args.noise_rate, 7, random_state=args.seed,
            )
        else:
            noisy, actual_rate = noisify(
                7, clean.tolist(), "sym", args.noise_rate, random_state=args.seed
            )
    else:
        noisy, actual_rate = clean.copy(), 0.0
    label_path = os.path.join(dataset_root, "dermamnist_noisy.pt")
    torch.save({
        "clean_label": clean.tolist(),
        f"{args.noise_type}_label": np.asarray(noisy, dtype=np.int64).tolist(),
        "noise_type": args.noise_type,
        "noise_rate": float(args.noise_rate),
        "actual_noise_rate": float(actual_rate),
        "seed": int(args.seed),
    }, label_path)
    print(f"Официальные разбиения: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    noise_name = "IDN" if args.noise_type == "instance" else "симметричный шум"
    print(f"{noise_name}: задано {args.noise_rate:.2%}, фактически {actual_rate:.2%}")
    print(f"Метки сохранены в {label_path}")


if __name__ == "__main__":
    main()
