"""Normalize an officially obtained DRTiD release for the local pipeline.

The official annotations contain one Macula and one Optic disc image per case.
This adapter uses the Macula view once per case, and keeps expert grades as the
class target while storing community grades separately for DynaCor.
"""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CLEAN_ROOT = PROJECT_DIR / 'data' / 'drtid' / 'source' / 'DRTiD'
DEFAULT_OUTPUT = PROJECT_DIR / 'data' / 'drtid' / 'DRTiD_clean'
GRADE_NAMES = {'no dr': 0, 'no diabetic retinopathy': 0, 'normal': 0,
               'mild': 1, 'mild npdr': 1,
               'moderate': 2, 'moderate npdr': 2,
               'severe': 3, 'severe npdr': 3,
               'proliferative': 4, 'proliferative dr': 4, 'pdr': 4}


def get_column(row, desired):
    columns = {key.strip().casefold(): key for key in row}
    if desired.casefold() not in columns:
        raise ValueError(f'CSV lacks column {desired!r}; found columns {list(row)}')
    return row[columns[desired.casefold()]]


def image_id(value):
    return Path(str(value).strip().replace('\\', '/')).stem


def parse_grade(value):
    text = str(value).strip().casefold()
    try:
        grade = int(float(text))
    except ValueError:
        grade = GRADE_NAMES.get(text, -1)
    if grade not in range(5):
        raise ValueError(f'Unknown DRTiD grade {value!r}; expected 0..4 or known grade name')
    return grade


def read_annotations(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    result = {}
    for row in rows:
        key = image_id(get_column(row, 'Macula'))
        if key in result:
            raise ValueError(f'Duplicate Macula id {key!r} in {path}')
        result[key] = parse_grade(get_column(row, 'Grade'))
    if not result:
        raise ValueError(f'No annotation rows in {path}')
    return result


def resolve_image(images_dir, key):
    for suffix in ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'):
        candidate = images_dir / f'{key}{suffix}'
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Could not find Macula image {key} under {images_dir}')


def put_case(source, output, split, grade, key):
    destination = output / split / str(grade) / (key + source.suffix.lower())
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser(description='Prepare official DRTiD files for DynaCor')
    parser.add_argument('--clean-root', type=Path, default=DEFAULT_CLEAN_ROOT,
                        help='official expert-verified DRTiD root containing Ground Truths and Original Images')
    parser.add_argument('--initial-train-csv', type=Path, required=True,
                        help='CSV from DRTiD initial/community-screening release')
    parser.add_argument('--images-dir', type=Path, default=None,
                        help='image folder; default: <clean-root>/Original Images')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    clean_root = args.clean_root.resolve()
    images_dir = (args.images_dir or (clean_root / 'Original Images')).resolve()
    train_csv = clean_root / 'Ground Truths' / 'DR_grade' / 'a. DR_grade_Training.csv'
    test_csv = clean_root / 'Ground Truths' / 'DR_grade' / 'b. DR_grade_Testing.csv'
    for required in (train_csv, test_csv, args.initial_train_csv.resolve(), images_dir):
        if not required.exists():
            raise FileNotFoundError(
                f'Missing {required}\nGet DRTiD from its official repository, then pass '
                '--initial-train-csv pointing to the initial community-label CSV.'
            )

    clean_train = read_annotations(train_csv)
    community_train = read_annotations(args.initial_train_csv.resolve())
    test_annotations = read_annotations(test_csv)
    shared = sorted(clean_train.keys() & community_train.keys())
    if len(shared) != len(clean_train):
        missing = sorted(clean_train.keys() - community_train.keys())
        raise ValueError(f'Community CSV is missing {len(missing)} expert-train cases; example: {missing[:5]}')

    keys = np.asarray(shared)
    targets = np.asarray([clean_train[key] for key in shared], dtype=np.int64)
    train_keys, val_keys = train_test_split(
        keys, test_size=0.2, random_state=args.seed, stratify=targets
    )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'val', 'test'):
        for grade in range(5):
            (output / split / str(grade)).mkdir(parents=True, exist_ok=True)
    for split, split_keys, annotations in (
        ('train', train_keys, clean_train), ('val', val_keys, clean_train),
        ('test', np.asarray(sorted(test_annotations)), test_annotations),
    ):
        for key in split_keys:
            src = resolve_image(images_dir, str(key))
            put_case(src, output, split, annotations[str(key)], str(key))

    # ImageFolder orders paths lexicographically inside each class. Persist
    # community labels in exactly the same order used by its train loader.
    train_folder = ImageFolder(output / 'train')
    noisy_by_name = {key + resolve_image(images_dir, key).suffix.lower(): community_train[key]
                     for key in shared}
    ordered_clean, ordered_noisy = [], []
    for path, target in train_folder.samples:
        name = Path(path).name
        ordered_clean.append(int(target))
        ordered_noisy.append(int(noisy_by_name[name]))
    label_file = output.parent / 'drtid_labels.pt'
    torch.save({'clean_label': ordered_clean, 'real_label': ordered_noisy}, label_file)

    manifest = {
        'dataset': 'DRTiD', 'view': 'Macula', 'image_size': 512,
        'seed': args.seed, 'train_cases': len(train_keys), 'val_cases': len(val_keys),
        'test_cases': len(test_annotations), 'community_expert_disagreement_train':
            float(np.mean(np.asarray(ordered_clean) != np.asarray(ordered_noisy))),
        'train_csv': str(train_csv), 'community_csv': str(args.initial_train_csv.resolve()),
    }
    with open(output.parent / 'drtid_manifest.json', 'w', encoding='utf-8') as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f'Community labels saved to {label_file}')


if __name__ == '__main__':
    main()
