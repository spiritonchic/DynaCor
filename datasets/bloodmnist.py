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

transform_blood_weak = transforms.Compose([
    transforms.Resize((224, 224)),             # было 64
    transforms.RandomCrop(224, padding=4),    # было 64
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

transform_blood_none = transforms.Compose([
    transforms.Resize((224, 224)),             # было 64
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class bloodmnist_dataset_noisy(cifar_dataset_noisy):

    CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7']   # порядок ImageFolder (алфавитный)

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

        if self.run_mode == "train" and (self.cor_rate > 0):
            self.is_cor = True
            self.corrupting_process()

    # ─────────────────────────────────────────────
    # Загрузка
    # ─────────────────────────────────────────────
    def download(self, dataset):
        # Учитываем папку bloodmnist, в которую сохранил prepare_bloodmnist.py
        self.data_root = os.path.join(self.root_dir, "bloodmnist", "BloodMNIST_clean")
        self.nb_classes = len(self.CLASSES)

        # Проверяем наличие папок train и test
        required = [
            os.path.join(self.data_root, "train"),
            os.path.join(self.data_root, "val"),
            os.path.join(self.data_root, "test"),
            # Файл меток тоже лежит внутри папки bloodmnist
            os.path.join(self.root_dir, "bloodmnist", "bloodmnist_noisy.pt"),
        ]
        for p in required:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"[BloodMNIST] не найден обязательный путь: {p}\n"
                    f"Убедитесь, что вы запустили prepare_bloodmnist.py"
                )

    def basic_process(self):
        # ЛЕНИВАЯ ЗАГРУЗКА
        if self.run_mode in ("val", "test"):
            self.test_folder = ImageFolder(root=os.path.join(self.data_root, self.run_mode))
            self.num_data = len(self.test_folder)
            self.test_label = self.test_folder.targets
        else:
            self.train_folder = ImageFolder(root=os.path.join(self.data_root, "train"))
            self.num_data = len(self.train_folder)
            self.train_label = list(self.train_folder.targets)

        print(f"[BloodMNIST] mode={self.run_mode:5s} | num_data={self.num_data} | classes={self.CLASSES}")

    def noisy_process(self):
        # Synthetic labels are prepared once and stored separately from clean labels.
        if self.noise_type not in ("sym", "instance"):
            raise ValueError("BloodMNIST supports --noise_type sym or instance")
        label_data = torch.load(self.noise_file, map_location="cpu")
        clean_labels = np.asarray(label_data["clean_label"], dtype=np.int64)
        if not np.array_equal(clean_labels, np.asarray(self.train_label, dtype=np.int64)):
            raise ValueError("Метки в bloodmnist_noisy.pt не совпадают с порядком ImageFolder; запустите prepare_bloodmnist.py заново.")
        if not np.isclose(float(label_data["noise_rate"]), float(self.noise_rate)):
            raise ValueError(
                f"В файле подготовлен noise_rate={label_data['noise_rate']}, "
                f"а запрошен {self.noise_rate}. Запустите единый run_bloodmnist.py "
                "с нужным --noise-rate."
            )
        if int(label_data["seed"]) != int(self.random_state):
            raise ValueError("Seed шума не совпадает. Запустите run_bloodmnist.py с тем же --seed.")

        prepared_type = label_data.get("noise_type", "sym")
        if prepared_type != self.noise_type:
            raise ValueError(
                f"В файле подготовлен noise_type={prepared_type}, а запрошен {self.noise_type}. "
                "Повторно запустите prepare_bloodmnist.py с нужным --noise-type."
            )
        label_key = f"{self.noise_type}_label"
        self.train_noisy_label_arr = np.asarray(label_data[label_key], dtype=np.int64)
        if len(self.train_noisy_label_arr) != self.num_data:
            raise ValueError("Размер sym_label не совпадает с размером BloodMNIST train.")
        self.train_noisy_label = self.train_noisy_label_arr.tolist()
        self.noise_or_not = self.train_noisy_label_arr != clean_labels
        actual_rate = float(self.noise_or_not.mean())
        print(f"noise_type: {self.noise_type}, noise_ratio(setting):{self.noise_rate:.2%}, actual noise_ratio: {actual_rate:.2%}")
        self.noise_rate = actual_rate

    def corrupting_process(self):
        self.cor_idx = self._get_cor_index()
        cor_label_arr = np.array(self.train_label)[self.cor_idx]
        cor_noise_label_arr = self.train_noisy_label_arr[self.cor_idx]

        cor_noise_label_arr_corrupted, _ = noisify(
            self.nb_classes, cor_noise_label_arr.tolist(), "sym", 1.0
        )

        self.train_label = self.train_label + cor_label_arr.tolist()
        self.train_noisy_label = self.train_noisy_label + cor_noise_label_arr_corrupted.tolist()

        cor_noise_or_not = cor_label_arr != cor_noise_label_arr_corrupted
        self.noise_or_not = np.concatenate([self.noise_or_not, cor_noise_or_not])
        print(f"corrupting ratio: {self.cor_rate:.0%}, overall noise_rate: {self.noise_or_not.mean():.2%}")

    def __getitem__(self, index):
        if self.run_mode == "train":
            if index >= self.num_data:
                img_idx = self.cor_idx[index - self.num_data]
                img, _ = self.train_folder[img_idx]
                target = self.train_noisy_label[index]
                img = self.transform["cor"](img)
            else:
                img, _ = self.train_folder[index]
                target = self.train_noisy_label[index]
                img = self.transform["train"](img)
            return img, target, index
        else:
            img, _ = self.test_folder[index]
            target = self.test_label[index]
            img = self.transform["test"](img)
            return img, target

    def __len__(self):
        if self.run_mode == "train":
            return len(self.train_label)
        else:
            return len(self.test_label)

    # ─────────────────────────────────────────────
    # Метки из .pt (перегружаем, чтобы срезать по train_idx)
    # ─────────────────────────────────────────────
    def load_label_human_cifarN(self, noise_type):
        # Переопределяем путь, так как в аргументах передается путь к breast_us,
        # а нам нужен bloodmnist_noisy.pt
        pt_path = os.path.join(self.root_dir, "bloodmnist", "bloodmnist_noisy.pt")

        label_data = torch.load(pt_path, map_location="cpu")

        key_map = {'worst': 'worse_label'}
        key = key_map.get(noise_type, 'worse_label')

        labels_train = np.array(label_data[key])
        clean_train = np.array(label_data['clean_label'])

        assert len(labels_train) == self.num_data, (
            f"Размер меток ({len(labels_train)}) не совпадает с числом картинок ({self.num_data})"
        )

        actual_rate = (labels_train != clean_train).mean()
        print(f"[BloodMNIST] Загружен ключ '{key}'; доля шума = {actual_rate:.2%}")

        return torch.tensor(labels_train, dtype=torch.long).reshape(-1)

# ─────────────────────────────────────────────
# CLIP-вариант: работает с предвычисленными эмбеддингами
# ─────────────────────────────────────────────
import pickle


class bloodmnist_dataset_noisy_clip(bloodmnist_dataset_noisy):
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

        print(f"[bloodmnist-clip] mode={self.run_mode:5s} | "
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
