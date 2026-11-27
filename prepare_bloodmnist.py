import os
import numpy as np
import torch
from PIL import Image
from medmnist import BloodMNIST

# --- Настройки ---
ROOT_DIR = "./data/bloodmnist/BloodMNIST_clean"
NOISE_RATE = 0.2
NUM_CLASSES = 8
OUT_PT_PATH = "./data/bloodmnist/bloodmnist_noisy.pt"

def save_split_to_folder(dataset, split_name):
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

def inject_symmetric_noise(labels, noise_rate, num_classes):
    rng = np.random.RandomState(42)
    noisy = labels.copy()
    n_noisy = int(len(noisy) * noise_rate)
    idx = rng.choice(len(noisy), n_noisy, replace=False)
    for i in idx:
        candidates = [c for c in range(num_classes) if c != labels[i]]
        noisy[i] = rng.choice(candidates)
    return noisy

if __name__ == "__main__":
    print("Скачивание BloodMNIST...")
    train_ds = BloodMNIST(split='train', download=True, root='./data', size=224)
    val_ds = BloodMNIST(split='val', download=True, root='./data', size=224)
    test_ds = BloodMNIST(split='test', download=True, root='./data', size=224)

    save_split_to_folder(train_ds, 'train')
    save_split_to_folder(val_ds, 'val')
    save_split_to_folder(test_ds, 'test')

    from torchvision.datasets import ImageFolder

    print("Чтение меток из папок для правильного порядка...")
    train_folder = ImageFolder(root=os.path.join(ROOT_DIR, 'train'))
    clean_labels = np.array(train_folder.targets)  # Теперь порядок строго 0,0,0...1,1,1...

    print("Генерация 20% симметричного шума...")
    noisy_labels = inject_symmetric_noise(clean_labels, NOISE_RATE, NUM_CLASSES)

    human_labels = {
        "clean_label": clean_labels,
        "worse_label": noisy_labels,
    }
    torch.save(human_labels, OUT_PT_PATH)
    print(f"Готово! Метки сохранены в {OUT_PT_PATH}")