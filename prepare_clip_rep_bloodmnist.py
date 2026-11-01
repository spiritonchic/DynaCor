"""
prepare_clip_rep_bloodmnist.py
==============================
Извлекает CLIP-фичи для BloodMNIST и сохраняет в формате,
понятном DynaCor.
"""

import os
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


DATASET_ROOT = "../data/bloodmnist/BloodMNIST_clean"
OUTPUT_DIR   = "./data_rep/bloodmnist/clip"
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

    print("[clip-rep] загрузка train ...")
    train_ds = ImageFolder(os.path.join(DATASET_ROOT, "train"), transform=transform_clip_none)
    print(f"[clip-rep] train: {len(train_ds)} images, {train_ds.classes}")

    print("[clip-rep] загрузка test ...")
    test_ds = ImageFolder(os.path.join(DATASET_ROOT, "test"), transform=transform_clip_none)
    print(f"[clip-rep] test:  {len(test_ds)} images")

    # cor - та же train, но с flip
    cor_ds = ImageFolder(os.path.join(DATASET_ROOT, "train"), transform=transform_clip_flip)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=0)
    cor_loader   = DataLoader(cor_ds,   batch_size=32, shuffle=False, num_workers=0)

    model, _ = clip.load(CLIP_MODEL, device, jit=False)
    model.eval()

    print("[clip-rep] encoding train ...")
    train_feats, train_labels = encode(model, train_loader, device)

    print("[clip-rep] encoding test ...")
    test_feats, test_labels = encode(model, test_loader, device)

    print("[clip-rep] encoding cor (flip) ...")
    cor_feats, cor_labels = encode(model, cor_loader, device)

    saved = {
        'train': [train_feats, train_labels],
        'test':  [test_feats,  test_labels],
        'cor':   [cor_feats,   cor_labels],
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "none_flip.pth")
    with open(out_path, "wb") as f:
        pickle.dump(saved, f)

    print(f"\n[clip-rep] saved: {out_path}")
    print(f"[clip-rep] train feats: {train_feats.shape}")
    print(f"[clip-rep] test feats:  {test_feats.shape}")
    print(f"[clip-rep] cor feats:   {cor_feats.shape}")


if __name__ == "__main__":
    main()