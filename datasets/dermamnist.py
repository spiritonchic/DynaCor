"""DermaMNIST adapter using MedMNIST's official train/validation/test split."""

import os

import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder

from .bloodmnist import bloodmnist_dataset_noisy


transform_derma_weak = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomCrop(224, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

transform_derma_none = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class dermamnist_dataset_noisy(bloodmnist_dataset_noisy):
    CLASSES = [str(i) for i in range(7)]

    def __init__(self, dataset, root_dir, mode, transform=None,
                 noise_type="clean", noise_rate=0, noise_file="",
                 cor_rate=0, random_state=0, **kwargs):
        self.dataset = dataset
        self.root_dir = root_dir
        self.run_mode = mode
        self.cor_rate = cor_rate
        self.is_cor = False
        self.noise_type = noise_type
        self.noise_rate = noise_rate
        self.noise_file = noise_file
        self.random_state = random_state
        self.transform = {key: globals()[name] for key, name in (transform or {}).items()}
        self.__dict__.update(kwargs)
        self.download(dataset)
        self.basic_process()
        if "clean" not in self.noise_type and mode == "train":
            self.noisy_process()
        if mode == "train" and self.cor_rate > 0:
            self.is_cor = True
            self.corrupting_process()

    def download(self, dataset):
        self.data_root = os.path.join(self.root_dir, "dermamnist", "DermaMNIST_clean")
        self.nb_classes = len(self.CLASSES)
        for path in (
            os.path.join(self.data_root, "train"),
            os.path.join(self.data_root, "val"),
            os.path.join(self.data_root, "test"),
            os.path.join(self.root_dir, "dermamnist", "dermamnist_noisy.pt"),
        ):
            if not os.path.exists(path):
                raise FileNotFoundError(f"[DermaMNIST] не найден {path}; запустите prepare_dermamnist.py")

    def basic_process(self):
        split = self.run_mode if self.run_mode in ("train", "val", "test") else "test"
        folder = ImageFolder(os.path.join(self.data_root, split))
        if folder.classes != self.CLASSES:
            raise RuntimeError(f"DermaMNIST: неверный порядок классов {folder.classes}")
        self.num_data = len(folder)
        if self.run_mode == "train":
            self.train_folder = folder
            self.train_label = list(folder.targets)
        else:
            self.test_folder = folder
            self.test_label = folder.targets
        print(f"[DermaMNIST] mode={self.run_mode} | num_data={self.num_data} | classes=7")

    def noisy_process(self):
        if self.noise_type not in ("sym", "instance"):
            raise ValueError("DermaMNIST supports --noise_type sym or instance")
        labels = torch.load(self.noise_file, map_location="cpu", weights_only=True)
        clean = np.asarray(labels["clean_label"], dtype=np.int64)
        if not np.array_equal(clean, np.asarray(self.train_label, dtype=np.int64)):
            raise ValueError("DermaMNIST noisy labels не совпадают с train ImageFolder; повторите prepare_dermamnist.py")
        if not np.isclose(float(labels["noise_rate"]), float(self.noise_rate)):
            raise ValueError("noise_rate в файле меток отличается от параметров запуска")
        if int(labels["seed"]) != int(self.random_state):
            raise ValueError("seed меток отличается от параметров запуска")
        prepared_type = labels.get("noise_type", "sym")
        if prepared_type != self.noise_type:
            raise ValueError(
                f"В файле подготовлен noise_type={prepared_type}, а запрошен {self.noise_type}. "
                "Повторно запустите prepare_dermamnist.py с нужным --noise-type."
            )
        self.train_noisy_label_arr = np.asarray(
            labels[f"{self.noise_type}_label"], dtype=np.int64
        )
        if len(self.train_noisy_label_arr) != self.num_data:
            raise ValueError("Число меток не совпадает с DermaMNIST train")
        self.train_noisy_label = self.train_noisy_label_arr.tolist()
        self.noise_or_not = self.train_noisy_label_arr != clean
        self.noise_rate = float(self.noise_or_not.mean())
        print(f"noise_type: {self.noise_type}, actual noise_ratio: {self.noise_rate:.2%}")
