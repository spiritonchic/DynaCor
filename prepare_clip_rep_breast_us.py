"""
prepare_clip_rep_breast_us.py
=============================
Генерирует CLIP-фичи для breast_us и сохраняет в формате,
который ожидает cifar_dataset_noisy_clip:
    {'train': [feats, labels], 'test': [feats, labels], 'cor': [feats, labels]}
"""

import os
import json
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms import (
    Compose, Resize, CenterCrop, ToTensor, Normalize,
    Lambda, RandomHorizontalFlip,
)
from PIL import Image
import clip


DATASET_ROOT = "../data/breast_us"
OUTPUT_DIR   = "./data_rep/breast_us/clip"
CLIP_MODEL   = "ViT-B/32"


def _convert_RGB(image):
    return image.convert("RGB")


transform_clip_none = Compose([
    Resize(224),
    CenterCrop(224),
    Lambda(_convert_RGB),
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073),
              (0.26862954, 0.26130258, 0.27577711)),
])

transform_clip_flip = Compose([
    Resize(224),
    RandomHorizontalFlip(p=1),
    CenterCrop(224),
    Lambda(_convert_RGB),
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073),
              (0.26862954, 0.26130258, 0.27577711)),
])


class SplitImageFolder(Dataset):
    def __init__(self, imgs, labels, transform):
        self.imgs = imgs
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = Image.fromarray(self.imgs[i])
        return self.transform(img), int(self.labels[i])


def encode(model, loader, device):
    feats, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            f = model.encode_image(imgs)
            feats.append(f.cpu().numpy())
            labels.append(lbls.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[clip-rep] device={device}")

    with open(os.path.join(DATASET_ROOT, "split.json")) as f:
        split = json.load(f)

    folder = ImageFolder(os.path.join(DATASET_ROOT, "images"))
    print(f"[clip-rep] classes: {folder.classes}")

    # Готовим все картинки в память 224×224
    resize = transforms.Resize((224, 224))
    N = len(folder)
    all_imgs   = np.zeros((N, 224, 224, 3), dtype=np.uint8)
    all_labels = np.zeros(N, dtype=np.int64)
    for i in range(N):
        img, lbl = folder[i]
        if img.mode != "RGB":
            img = img.convert("RGB")
        all_imgs[i]   = np.array(resize(img))
        all_labels[i] = lbl

    def make_loader(key, transform, bs=32):
        idx = np.array(split[key], dtype=np.int64)
        ds  = SplitImageFolder(all_imgs[idx], all_labels[idx], transform)
        return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

    model, _ = clip.load(CLIP_MODEL, device, jit=False)
    model.eval()

    print("[clip-rep] encoding train ...")
    saved = {}
    saved['train'] = list(encode(model, make_loader('train', transform_clip_none), device))
    print("[clip-rep] encoding test ...")
    saved['test']  = list(encode(model, make_loader('test',  transform_clip_none), device))
    print("[clip-rep] encoding cor  ...")
    saved['cor']   = list(encode(model, make_loader('train', transform_clip_flip), device))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, "none_flip.pth")
    with open(out, "wb") as f:
        pickle.dump(saved, f)
    print(f"[clip-rep] saved: {out}")
    print(f"[clip-rep] train feats:  {saved['train'][0].shape}")
    print(f"[clip-rep] train labels: {saved['train'][1].shape}")
    print(f"[clip-rep] test feats:   {saved['test'][0].shape}")


if __name__ == "__main__":
    main()