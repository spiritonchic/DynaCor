"""Download DermaMNIST, run DynaCor, then evaluate its filtered train set."""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MASK_PATH = PROJECT_DIR / "results" / "dynacor_mask_dermamnist_resnet50.npy"


def run_step(title, command):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)
    print("$ " + " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Подготовить DermaMNIST, запустить DynaCor и оценить отфильтрованный train"
    )
    parser.add_argument("--noise-rate", type=float, default=0.2)
    parser.add_argument("--cor-rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size; 8 is a conservative starting point for a 6 GiB GPU")
    parser.add_argument("--epochs", type=int, default=100, help="Эпохи DynaCor")
    parser.add_argument("--eval-epochs", type=int, default=30, help="Эпохи финального ResNet50")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.noise_rate < 1 or not 0 <= args.cor_rate < 1:
        parser.error("noise-rate и cor-rate должны быть в [0, 1)")
    if min(args.batch_size, args.epochs, args.eval_epochs) < 1:
        parser.error("batch size и количество эпох должны быть положительными")

    py = sys.executable
    run_step("1/3 · Скачивание и подготовка DermaMNIST", [
        py, "-u", "prepare_dermamnist.py",
        "--noise-rate", str(args.noise_rate), "--seed", str(args.seed),
    ])
    run_step("2/3 · DynaCor с симметричным шумом", [
        py, "-u", "main.py", "--dataset", "dermamnist", "--net", "resnet50",
        "--noise_type", "sym", "--noise_rate", str(args.noise_rate),
        "--cor_rate", str(args.cor_rate), "--batch_size", str(args.batch_size),
        "--num_epochs", str(args.epochs), "--num_workers", str(args.num_workers),
        "--seed", str(args.seed), "--random_state", str(args.seed),
    ])
    run_step("3/3 · Обучение после фильтрации и held-out test", [
        py, "-u", "retrain_clean_bloodmnist.py", "--dataset", "dermamnist",
        "--net", "resnet50", "--mask_path", str(MASK_PATH),
        "--batch_size", str(args.batch_size), "--epochs", str(args.eval_epochs),
        "--num_workers", str(args.num_workers),
    ])


if __name__ == "__main__":
    main()
