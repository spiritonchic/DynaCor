import os
import numpy as np
import torch
from PIL import Image
from medmnist import PathMNIST
from torchvision.datasets import ImageFolder

ROOT_DIR = "./data/pathmnist/PathMNIST_clean"
NOISE_RATE = 0.2
NUM_CLASSES = 9
OUT_PT_PATH = "./data/pathmnist/pathmnist_noisy.pt"


def save_split_to_folder(dataset, split_name):
    print(f"Сохранение {split_name} набора (это может занять пару минут)...")
    for idx in range(len(dataset)):
        img, label = dataset[idx]
        label_str = str(label[0] if isinstance(label, np.ndarray) else label)
        class_dir = os.path.join(ROOT_DIR, split_name, label_str)
        os.makedirs(class_dir, exist_ok=True)

        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img.save(os.path.join(class_dir, f'{idx:06d}.png'))


def inject_noise(labels, rate, num_classes):
    rng = np.random.RandomState(42)
    noisy = labels.copy()
    idx = rng.choice(len(noisy), int(len(noisy) * rate), replace=False)
    for i in idx:
        candidates = [c for c in range(num_classes) if c != labels[i]]
        noisy[i] = rng.choice(candidates)
    return noisy


if __name__ == "__main__":
    print("Скачивание PathMNIST (если не скачан)...")
    train_ds = PathMNIST(split='train', download=True, root='./data')
    val_ds = PathMNIST(split='val', download=True, root='./data')
    test_ds = PathMNIST(split='test', download=True, root='./data')

    save_split_to_folder(train_ds, 'train')
    save_split_to_folder(val_ds, 'val')
    save_split_to_folder(test_ds, 'test')

    print("Чтение меток из папок для правильного порядка...")
    train_folder = ImageFolder(root=os.path.join(ROOT_DIR, 'train'))
    clean_labels = np.array(train_folder.targets)

    noisy_labels = inject_noise(clean_labels, NOISE_RATE, NUM_CLASSES)

    torch.save({"clean_label": clean_labels, "worse_label": noisy_labels}, OUT_PT_PATH)
    print(f"Готово! Метки в {OUT_PT_PATH}. Доля шума: {(noisy_labels != clean_labels).mean():.2%}")