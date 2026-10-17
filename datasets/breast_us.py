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

transform_breast_weak = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomCrop(64, padding=8),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

transform_breast_none = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class breast_us_dataset_noisy(cifar_dataset_noisy):

    CLASSES = ['benign', 'malignant', 'normal']   # порядок ImageFolder (алфавитный)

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
        # root_dir из presets = "../data", наш датасет лежит в подпапке breast_us
        self.data_root = os.path.join(self.root_dir, "breast_us")

        self.base_folder = "images"
        self.nb_classes  = len(self.CLASSES)

        required = [
            os.path.join(self.data_root, "images"),
            os.path.join(self.data_root, "breast_us_human.pt"),
            os.path.join(self.data_root, "split.json"),
        ]
        for p in required:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"[breast_us] не найден обязательный путь: {p}\n"
                    f"Ожидаемая структура:\n"
                    f"  {self.data_root}/images/{{benign,malignant,normal}}/\n"
                    f"  {self.data_root}/breast_us_human.pt\n"
                    f"  {self.data_root}/split.json"
                )

    def basic_process(self):
        with open(os.path.join(self.data_root, "split.json")) as f:
            split = json.load(f)

        img_root = os.path.join(self.data_root, "images")
        folder = ImageFolder(root=img_root)   # без transform → PIL

        if folder.classes != self.CLASSES:
            raise RuntimeError(
                f"[breast_us] порядок классов {folder.classes} "
                f"не совпадает с ожидаемым {self.CLASSES}"
            )

        # ─── Ресайз всех изображений к единому размеру ───
        # Картинки в датасете разного размера, поэтому приводим к 224×224
        # ровно так же, как это делают transform_breast_*.
        resize = transforms.Resize((64, 64))

        N = len(folder)
        H, W = 64, 64
        C = 3
        all_imgs   = np.zeros((N, H, W, C), dtype=np.uint8)
        all_labels = np.zeros(N, dtype=np.int64)

        for i in range(N):
            img, lbl = folder[i]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = resize(img)               # PIL → PIL 224×224
            all_imgs[i]   = np.array(img)
            all_labels[i] = lbl

        if self.run_mode == "test":
            idx = np.array(split["test"], dtype=np.int64)
            self.test_data  = all_imgs[idx]
            self.test_label = all_labels[idx].tolist()
        else:
            idx = np.array(split["train"], dtype=np.int64)
            self.train_data  = all_imgs[idx]
            self.train_label = all_labels[idx].tolist()

        self.num_data = len(idx)

        print(f"[breast_us] root={self.data_root}")
        print(f"[breast_us] mode={self.run_mode:5s} | "
              f"num_data={self.num_data:5d} | classes={self.CLASSES} | "
              f"img_size={H}x{W}")

    # ─────────────────────────────────────────────
    # Метки из .pt (перегружаем, чтобы срезать по train_idx)
    # ─────────────────────────────────────────────
    def load_label_human_cifarN(self, noise_type):
        """
        ВАЖНО: .pt-файл уже содержит метки только для train-подмножества
        (1263 штуки, в порядке split['train']). Ничего срезать не надо.
        """
        label_data = torch.load(self.noise_file, map_location="cpu")

        key_map = {
            'worst': 'worse_label',
            'aggre': 'aggre_label',
            'one':   'random_label1',
            'two':   'random_label2',
            'three': 'random_label3',
        }
        if noise_type not in key_map:
            raise KeyError(
                f"[breast_us] неизвестный ключ '{noise_type}'. "
                f"Ожидается один из {list(key_map.keys())}"
            )
        key = key_map[noise_type]

        labels_train = np.array(label_data[key])
        clean_train  = np.array(label_data['clean_label'])

        # Страховка: .pt должен совпадать по длине с train-подмножеством
        assert len(labels_train) == self.num_data, (
            f"[breast_us] размер меток в .pt ({len(labels_train)}) "
            f"не совпадает с числом train картинок ({self.num_data}). "
            f"Перегенерируй .pt через prepare_breast_data.py."
        )

        # Страховка: clean_label из .pt должен совпадать с ImageFolder
        assert (np.array(self.train_label) == clean_train).all(), (
            "[breast_us] clean_label в .pt не совпадает с метками ImageFolder.\n"
            "Проверь, что split.json и .pt построены из одного корня."
        )

        actual_rate = (labels_train != clean_train).mean()
        print(f"[breast_us] Загружен ключ '{key}' из {self.noise_file}; "
              f"фактическая доля шума = {actual_rate:.2%}")

        return torch.tensor(labels_train, dtype=torch.long).reshape(-1)

# ─────────────────────────────────────────────
# CLIP-вариант: работает с предвычисленными эмбеддингами
# ─────────────────────────────────────────────
import pickle


class breast_us_dataset_noisy_clip(breast_us_dataset_noisy):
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

        print(f"[breast_us-clip] mode={self.run_mode:5s} | "
              f"num_data={self.num_data} | feat_dim={feat_dim}")

    def corrupting_process(self):
        # cor-фичи уже посчитаны в prepare_clip_rep_breast_us.py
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