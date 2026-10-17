import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from cleanlab.filter import find_label_issues

# Импортируем ваши классы датасета и модели
from datasets.breast_us import breast_us_dataset_noisy_clip
from models import MLP

# --- Конфигурация ---
DATASET_ROOT = "../data/breast_us"
CLIP_REP_PATH = "./data_rep/breast_us/clip/none_flip.pth"
LABEL_FILE_PATH = os.path.join(DATASET_ROOT, "breast_us_human.pt")
NOISE_TYPE = "human_worst"  # Ключ из .pt файла

# Гиперпараметры для кросс-валидации
N_SPLITS = 5
BATCH_SIZE = 32
NUM_EPOCHS = 20
LR = 0.02
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_model(model, loader, optimizer, criterion):
    model.train()
    for features, labels, _ in loader:
        features, labels = features.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def get_predictions(model, loader):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for features, _, _ in loader:
            features = features.to(DEVICE)
            outputs = model(features)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)

def main():
    # 1. Загружаем тренировочный датасет (только фичи и шумные метки)
    # Мы используем CLIP-версию датасета, так как она возвращает готовые эмбеддинги
    train_dataset = breast_us_dataset_noisy_clip(
        dataset='breast_us',
        root_dir='../data',  # root_dir не используется в CLIP-версии, но требуется сигнатурой
        mode='train',
        transform=None,  # Не нужен, так как работаем с фичами
        noise_type=NOISE_TYPE,
        noise_file=LABEL_FILE_PATH,
        clip_rep_path=CLIP_REP_PATH,
        cor_rate=0,  # Для чистого эксперимента с CL
    )

    # Получаем шумные метки, на которых обучались
    noisy_labels = np.array(train_dataset.train_noisy_label)
    num_classes = train_dataset.nb_classes

    print(f"Всего тренировочных примеров: {len(train_dataset)}")
    print(f"Шумные метки: {noisy_labels.shape}, классы: {np.unique(noisy_labels)}")

    # 2. Кросс-валидация для получения out-of-sample предсказаний
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof_pred_probs = np.zeros((len(train_dataset), num_classes))

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(noisy_labels)), noisy_labels)):
        print(f"\n--- Фолд {fold + 1}/{N_SPLITS} ---")

        # Создаём Subset'ы для тренировки и валидации
        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(train_dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        # Инициализируем модель, оптимизатор и функцию потерь
        model = MLP([512, 512], num_classes).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LR)
        criterion = nn.CrossEntropyLoss()

        # Обучаем модель
        for epoch in range(NUM_EPOCHS):
            train_model(model, train_loader, optimizer, criterion)

        # Получаем вероятности для валидационного фолда
        fold_probs = get_predictions(model, val_loader)
        oof_pred_probs[val_idx] = fold_probs

    # 3. Используем cleanlab для поиска ошибок в разметке
    print("\n--- Поиск ошибок в разметке с помощью cleanlab ---")
    # Возвращаем индексы, отсортированные по уверенности в ошибке
    ranked_label_issues = find_label_issues(
        labels=noisy_labels,
        pred_probs=oof_pred_probs,
        return_indices_ranked_by='self_confidence',
    )

    print(f"Найдено потенциальных ошибок: {len(ranked_label_issues)}")
    print(f"Первые 10 индексов с наибольшей уверенностью в ошибке: {ranked_label_issues[:10]}")

    # 4. Оценка качества (сравнение с истинными шумными метками)
    # Загружаем истинные метки из .pt файла
    label_data = torch.load(LABEL_FILE_PATH, map_location="cpu")
    key_map = {'worst': 'worse_label', 'aggre': 'aggre_label', 'one': 'random_label1', 'two': 'random_label2', 'three': 'random_label3'}
    key = key_map[NOISE_TYPE.split('_')[1]]
    clean_labels_full = np.array(label_data['clean_label'])

    # Нам нужны только тренировочные индексы, чтобы сопоставить с noisy_labels
    # В нашем случае noisy_labels уже соответствуют тренировочному подмножеству
    # Для простоты сравним с clean_labels_full, так как порядок в .pt и в датасете совпадает
    # (это верно, так как мы используем тот же split.json)

    # Создаём булев массив: True, если метка была испорчена
    # Сравниваем шумную метку с чистой для каждого примера
    # В нашем случае clean_labels_full соответствует всем 1805 примерам,
    # а noisy_labels — только тренировочным (1263). Нужно взять соответствующие clean_labels.
    with open(os.path.join(DATASET_ROOT, "split.json")) as f:
        split = json.load(f)
    train_indices = np.array(split["train"])
    clean_labels_train = clean_labels_full

    # Истинные "шумные" примеры
    is_noisy_true = (noisy_labels != clean_labels_train)
    print(f"\nИстинное количество шумных примеров: {is_noisy_true.sum()}")

    # Предсказанные "шумные" примеры (все, что cleanlab пометил как issues)
    # Создаём булев массив размером с тренировочный набор
    is_noisy_pred = np.zeros(len(noisy_labels), dtype=bool)
    is_noisy_pred[ranked_label_issues] = True

    # Считаем F1-score
    from sklearn.metrics import f1_score
    f1 = f1_score(is_noisy_true, is_noisy_pred)
    print(f"F1-score для детекции шума (cleanlab): {f1:.4f}")

if __name__ == "__main__":
    main()