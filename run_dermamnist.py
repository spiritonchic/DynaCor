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
    parser.add_argument("--noise-type", choices=("sym", "instance"), default="sym",
                        help="Тип шума для обучения DynaCor (instance = IDN)")
    parser.add_argument("--cor-rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size; 8 is a conservative starting point for a 6 GiB GPU")
    parser.add_argument("--eval-batch-size", type=int, default=None,
                        help="Batch size for final train/validation/test; defaults to --batch-size")
    parser.add_argument("--epochs", type=int, default=100, help="Эпохи DynaCor")
    parser.add_argument("--eval-epochs", type=int, default=100,
                        help="Эпохи финального ResNet50 на отфильтрованных данных")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Пропустить скачивание и DynaCor; использовать существующие данные и маску",
    )
    parser.add_argument(
        "--no-filter", action="store_true",
        help="Пропустить DynaCor и обучить итоговую модель на всех train-примерах",
    )
    args = parser.parse_args()
    if not 0 <= args.noise_rate < 1 or not 0 <= args.cor_rate < 1:
        parser.error("noise-rate и cor-rate должны быть в [0, 1)")
    if min(args.batch_size, args.epochs, args.eval_epochs) < 1 or \
            (args.eval_batch_size is not None and args.eval_batch_size < 1):
        parser.error("batch size и количество эпох должны быть положительными")

    py = sys.executable
    if args.eval_only:
        data_root = PROJECT_DIR / "data" / "dermamnist" / "DermaMNIST_clean"
        required_splits = [data_root / split for split in ("train", "val", "test")]
        missing_splits = [str(path) for path in required_splits if not path.is_dir()]
        if missing_splits:
            parser.error(
                "--eval-only требует уже подготовленные train/val/test папки; не найдены: "
                + ", ".join(missing_splits)
            )
        if not args.no_filter and not MASK_PATH.is_file():
            parser.error(
                f"--eval-only требует маску {MASK_PATH}. Сначала запусти полный pipeline без --eval-only."
            )
        mode = "без фильтрации" if args.no_filter else "с существующей маской"
        print(f"--eval-only: скачивание и DynaCor пропущены; запуск {mode}.", flush=True)
    else:
        run_step("1/3 · Скачивание и подготовка DermaMNIST", [
            py, "-u", "prepare_dermamnist.py",
            "--noise-rate", str(args.noise_rate), "--noise-type", args.noise_type,
            "--seed", str(args.seed),
        ])
        if not args.no_filter:
            run_step(f"2/3 · DynaCor с шумом {args.noise_type}", [
                py, "-u", "main.py", "--dataset", "dermamnist", "--net", "resnet50",
                "--noise_type", args.noise_type, "--noise_rate", str(args.noise_rate),
                "--cor_rate", str(args.cor_rate), "--batch_size", str(args.batch_size),
                "--num_epochs", str(args.epochs), "--num_workers", str(args.num_workers),
                "--seed", str(args.seed), "--random_state", str(args.seed),
            ])

    step_title = "Обучение без фильтрации и held-out test" if args.no_filter else \
        "Обучение на отфильтрованных данных и held-out test"
    if not args.eval_only and not args.no_filter:
        step_title = "3/3 · " + step_title
    elif not args.eval_only and args.no_filter:
        step_title = "2/2 · " + step_title
    run_step(step_title, [
        py, "-u", "retrain_clean_bloodmnist.py", "--dataset", "dermamnist",
        "--net", "resnet50", "--mask_path", str(MASK_PATH),
        "--noise-type", args.noise_type,
        "--batch_size", str(args.batch_size), "--epochs", str(args.eval_epochs),
        "--eval-batch-size", str(args.eval_batch_size or args.batch_size),
        "--num_workers", str(args.num_workers),
    ] + (["--no-filter"] if args.no_filter else []))


if __name__ == "__main__":
    main()
