"""DRTiD adapter for DynaCor (one macula-centric image per case)."""

import os

import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder

from .cifar import cifar_dataset_noisy
from .utils_data import noisify


transform_drtid_weak = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.RandomCrop(512, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.372487, 0.217266, 0.119367),
                         (0.281526, 0.179457, 0.109162)),
])

transform_drtid_none = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize((0.372487, 0.217266, 0.119367),
                         (0.281526, 0.179457, 0.109162)),
])


class drtid_dataset_noisy(cifar_dataset_noisy):
    CLASSES = ['0', '1', '2', '3', '4']

    def __init__(self, dataset, root_dir, mode, transform=None,
                 noise_type='real', noise_rate=0, noise_file='',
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
        if transform:
            self.transform = {key: globals()[name] for key, name in transform.items()}
        self.__dict__.update(kwargs)

        self.data_root = os.path.join(root_dir, 'drtid', 'DRTiD_clean')
        self.nb_classes = len(self.CLASSES)
        self.basic_process()
        if mode == 'train' and noise_type != 'clean':
            self.noisy_process()
        if mode == 'train' and cor_rate > 0:
            self.is_cor = True
            self.corrupting_process()

    def basic_process(self):
        split = 'train' if self.run_mode == 'train' else ('val' if self.run_mode == 'val' else 'test')
        folder = ImageFolder(os.path.join(self.data_root, split))
        if folder.classes != self.CLASSES:
            raise RuntimeError(f'DRTiD: class order {folder.classes} != {self.CLASSES}')
        if self.run_mode == 'train':
            self.train_folder = folder
            self.train_label = list(folder.targets)
            self.num_data = len(folder)
        else:
            self.test_folder = folder
            self.test_label = folder.targets
            self.num_data = len(folder)
        print(f'[DRTiD] mode={self.run_mode} | cases={self.num_data} | view=Macula | size=512')

    def noisy_process(self):
        if self.noise_type != 'real':
            raise ValueError("DRTiD uses its community annotations: set --noise_type real")
        labels = torch.load(self.noise_file, map_location='cpu', weights_only=True)
        clean = np.asarray(labels['clean_label'], dtype=np.int64)
        noisy = np.asarray(labels['real_label'], dtype=np.int64)
        if not np.array_equal(clean, np.asarray(self.train_label, dtype=np.int64)):
            raise ValueError('DRTiD clean labels do not match prepared train folder order; rerun prepare_drtid.py')
        if len(noisy) != self.num_data:
            raise ValueError('DRTiD community labels length does not match train split')
        self.train_noisy_label_arr = noisy
        self.train_noisy_label = noisy.tolist()
        self.noise_or_not = noisy != clean
        self.noise_rate = float(self.noise_or_not.mean())
        print(f'[DRTiD] real community-vs-expert disagreement: {self.noise_rate:.2%}')

    def corrupting_process(self):
        # Generate paired synthetic examples without materializing another
        # in-memory copy of the large 512x512 images.
        self.cor_idx = self._get_cor_index()
        clean_copy_labels = np.asarray(self.train_label, dtype=np.int64)[self.cor_idx]
        noisy_copy_labels = self.train_noisy_label_arr[self.cor_idx]
        corrupted_labels, _ = noisify(
            self.nb_classes, noisy_copy_labels.tolist(), 'sym', 1.0
        )
        self.train_label.extend(clean_copy_labels.tolist())
        self.train_noisy_label.extend(corrupted_labels.tolist())
        copy_is_noisy = clean_copy_labels != corrupted_labels
        self.noise_or_not = np.concatenate([self.noise_or_not, copy_is_noisy])
        print(f'[DRTiD] added {len(self.cor_idx)} synthetic DynaCor examples')

    def __getitem__(self, index):
        if self.run_mode == 'train':
            if index >= self.num_data:
                image_index = self.cor_idx[index - self.num_data]
                image, _ = self.train_folder[image_index]
                image = self.transform['cor'](image)
            else:
                image, _ = self.train_folder[index]
                image = self.transform['train'](image)
            return image, self.train_noisy_label[index], index

        image, label = self.test_folder[index]
        return self.transform['test'](image), label

    def __len__(self):
        return len(self.train_noisy_label) if self.run_mode == 'train' else len(self.test_label)

