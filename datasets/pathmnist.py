"""
datasets/breast_us.py
=====================
Датасет УЗИ молочной железы (3 класса: benign / malignant / normal)
для пайплайна DynaCor.

Наследуется от cifar_dataset_noisy, переиспользует:
  - noisy_process (sym/asym/instance/human_*)
  - corrupting_process, _get_cor_index, _combine_data
  - __getitem__

Своё:
  - basic_process   — загрузка через ImageFolder + split.json
  - download        — просто проверка путей
  - load_label_human_cifarN — берёт метки для train-подмножества
"""

import os
import json
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder

from .cifar import (
    cifar_dataset_noisy,
    transform_clip_none,
    transform_clip_flip,
)
from .utils_data import noisify

# ─── Трансформации (находятся через globals()[v] в __init__) ───
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform_path_weak = transforms.Compose([
    transforms.Resize((32, 32)),             # было 64
    transforms.RandomCrop(32, padding=4),    # было 64
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

transform_path_none = transforms.Compose([
    transforms.Resize((32, 32)),             # было 64
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class pathmnist_dataset_noisy(cifar_dataset_noisy):

    CLASSES = ['0','1','2','3','4','5','6','7','8']   # порядок ImageFolder (алфавитный)

    def __init__(self, dataset, root_dir, mode, transform=None,
                 noise_type="clean", noise_rate=0, noise_file="",
                 cor_rate=0, random_state=0, **kwargs):

        # НЕ вызываем super().__init__ — нам нужно, чтобы globals()
        # резолвился в ЭТОМ модуле, а не в cifar.py
        self.dataset      = dataset
        self.root_dir     = root_dir
        self.run_mode     = mode
        self.cor_rate     = cor_rate
        self.is_cor       = False
        self.noise_type   = noise_type
        self.noise_rate   = noise_rate
        self.noise_file   = noise_file
        self.random_state = random_state

        self.keep_org_label = False
        self.cor_randomflip = False

        if transform:
            self.transform = {}
            for key, v in transform.items():
                self.transform[key] = globals()[v]

        self.__dict__.update(kwargs)

        self.download(dataset)
        self.basic_process()

        if 'clean' not in self.noise_type:
            self.noisy_process()

        if (self.run_mode != "test") and (self.cor_rate > 0):
            self.is_cor = True
            self.corrupting_process()

    # ─────────────────────────────────────────────
    # Загрузка
    # ─────────────────────────────────────────────
    def download(self, dataset):
        # Учитываем папку bloodmnist, в которую сохранил prepare_pathmnist.py
        self.data_root = os.path.join(self.root_dir, "pathmnist", "PathMNIST_clean")
        self.nb_classes = len(self.CLASSES)

        # Проверяем наличие папок train и test
        required = [
            os.path.join(self.data_root, "train"),
            os.path.join(self.data_root, "test"),
            # Файл меток тоже лежит внутри папки pathmnist
            os.path.join(self.root_dir, "pathmnist", "pathmnist_noisy.pt"),
        ]
        for p in required:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"[PathMNIST] не найден обязательный путь: {p}\n"
                    f"Убедитесь, что вы запустили prepare_pathmnist.py"
                )

    def basic_process(self):
        from torchvision.datasets import ImageFolder

        if self.run_mode == "test":
            # Для теста просто загружаем папку test
            test_folder = ImageFolder(root=os.path.join(self.data_root, "test"))
            self.num_data = len(test_folder)

            # Конвертируем в numpy для совместимости с DynaCor
            # (хотя можно и напрямую брать из folder)
            self.test_data = []
            self.test_label = []
            for i in range(self.num_data):
                img, lbl = test_folder[i]
                self.test_data.append(np.array(img))
                self.test_label.append(lbl)
            self.test_data = np.array(self.test_data)
        else:
            # Для тренировки загружаем папку train
            train_folder = ImageFolder(root=os.path.join(self.data_root, "train"))
            self.num_data = len(train_folder)
            self.train_label = train_folder.targets  # чистые метки от ImageFolder
            self.train_data = []
            for i in range(self.num_data):
                img, _ = train_folder[i]
                self.train_data.append(np.array(img))
            self.train_data = np.array(self.train_data)

        print(f"[PathMNIST] mode={self.run_mode:5s} | num_data={self.num_data} | classes={self.CLASSES}")

    # ─────────────────────────────────────────────
    # Метки из .pt (перегружаем, чтобы срезать по train_idx)
    # ─────────────────────────────────────────────
    def load_label_human_cifarN(self, noise_type):
        # Переопределяем путь, так как в аргументах передается путь к breast_us,
        # а нам нужен pathmnist_noisy.pt
        pt_path = os.path.join(self.root_dir, "pathmnist", "pathmnist_noisy.pt")

        label_data = torch.load(pt_path, map_location="cpu")

        key_map = {'worst': 'worse_label'}
        key = key_map.get(noise_type, 'worse_label')

        labels_train = np.array(label_data[key])
        clean_train = np.array(label_data['clean_label'])

        assert len(labels_train) == self.num_data, (
            f"Размер меток ({len(labels_train)}) не совпадает с числом картинок ({self.num_data})"
        )

        actual_rate = (labels_train != clean_train).mean()
        print(f"[PathMNIST] Загружен ключ '{key}'; доля шума = {actual_rate:.2%}")

        return torch.tensor(labels_train, dtype=torch.long).reshape(-1)

# ─────────────────────────────────────────────
# CLIP-вариант: работает с предвычисленными эмбеддингами
# ─────────────────────────────────────────────
import pickle


class pathmnist_dataset_noisy_clip(pathmnist_dataset_noisy):
    def __init__(self, dataset, root_dir, mode, transform=None,
                 noise_type="clean", noise_rate=0, noise_file="",
                 cor_rate=0, random_state=0, clip_rep_path='', **kwargs):

        self.dataset       = dataset
        self.root_dir      = root_dir
        self.run_mode      = mode
        self.cor_rate      = cor_rate
        self.is_cor        = False
        self.noise_type    = noise_type
        self.noise_rate    = noise_rate
        self.noise_file    = noise_file
        self.random_state  = random_state
        self.clip_rep_path = clip_rep_path

        if transform:
            self.transform = {}
            for key, v in transform.items():
                self.transform[key] = globals()[v]

        self.__dict__.update(kwargs)

        self.download(dataset)
        self.basic_process()

        if 'clean' not in self.noise_type:
            self.noisy_process()

        if (self.run_mode != "test") and (self.cor_rate > 0):
            self.is_cor = True
            self.corrupting_process()

    def basic_process(self):
        with open(self.clip_rep_path, "rb") as f:
            clip_reps = pickle.load(f)

        if self.run_mode == "test":
            self.test_data  = clip_reps['test'][0]
            self.test_label = clip_reps['test'][1].tolist()
            self.num_data   = self.test_data.shape[0]
            feat_dim        = self.test_data.shape[1]
        else:
            self.train_data  = clip_reps['train'][0]
            self.train_label = clip_reps['train'][1].tolist()
            self.num_data    = self.train_data.shape[0]
            feat_dim         = self.train_data.shape[1]

        print(f"[pathmnist-clip] mode={self.run_mode:5s} | "
              f"num_data={self.num_data} | feat_dim={feat_dim}")

    def corrupting_process(self):
        self.cor_idx = self._get_cor_index()

        with open(self.clip_rep_path, "rb") as f:
            clip_reps = pickle.load(f)

        cor_data = clip_reps['cor'][0][self.cor_idx]
        cor_label_arr = np.array(self.train_label)[self.cor_idx]
        cor_noise_label_arr = self.train_noisy_label_arr[self.cor_idx]

        cor_noise_label_arr_corrupted, _ = noisify(
            self.nb_classes, cor_noise_label_arr.tolist(), "sym", 1.0
        )
        self._combine_data(cor_data, cor_label_arr, cor_noise_label_arr_corrupted)

    def __getitem__(self, index):
        if self.run_mode == "train":
            feature = self.train_data[index]
            target  = self.train_noisy_label[index]
            return feature, target, index
        else:
            feature = self.test_data[index]
            target  = self.test_label[index]
            return feature, target

    def __len__(self):
        if self.run_mode != "test":
            return len(self.train_data)
        else:
            return len(self.test_data)