import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, Lambda, RandomHorizontalFlip
from PIL import Image
import clip

# --- ПУТИ К PATHMNIST ---
DATASET_ROOT = "../data/pathmnist/PathMNIST_clean"
OUTPUT_DIR   = "./data_rep/pathmnist/clip"
CLIP_MODEL   = "ViT-B/32"

def _convert_RGB(image):
    return image.convert("RGB")

transform_clip_none = Compose([
    Resize(224), CenterCrop(224), Lambda(_convert_RGB), ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])

transform_clip_flip = Compose([
    Resize(224), RandomHorizontalFlip(p=1), CenterCrop(224), Lambda(_convert_RGB), ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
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

    train_ds = ImageFolder(os.path.join(DATASET_ROOT, "train"), transform=transform_clip_none)
    test_ds  = ImageFolder(os.path.join(DATASET_ROOT, "test"),  transform=transform_clip_none)
    cor_ds   = ImageFolder(os.path.join(DATASET_ROOT, "train"), transform=transform_clip_flip)

    # batch_size=64, чтобы не переполнить память GPU
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=4)
    cor_loader   = DataLoader(cor_ds,   batch_size=64, shuffle=False, num_workers=4)

    model, _ = clip.load(CLIP_MODEL, device, jit=False)
    model.eval()

    print("[clip-rep] encoding train (90k images, это займет время) ...")
    train_feats, train_labels = encode(model, train_loader, device)

    print("[clip-rep] encoding test ...")
    test_feats, test_labels = encode(model, test_loader, device)

    print("[clip-rep] encoding cor (flip) ...")
    cor_feats, cor_labels = encode(model, cor_loader, device)

    saved = {'train': [train_feats, train_labels], 'test': [test_feats, test_labels], 'cor': [cor_feats, cor_labels]}

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "none_flip.pth")
    with open(out_path, "wb") as f:
        pickle.dump(saved, f)

    print(f"\n[clip-rep] saved: {out_path}")
    print(f"[clip-rep] train feats: {train_feats.shape}")

if __name__ == "__main__":
    main()