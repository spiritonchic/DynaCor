"""Prepare DRTiD, run DynaCor on real community labels, then evaluate filtering."""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MASK_PATH = PROJECT_DIR / 'results' / 'dynacor_mask_drtid_resnet50.npy'


def run_step(title, command):
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}", flush=True)
    print('$ ' + ' '.join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(
        description='Подготовить DRTiD, запустить DynaCor на реальных community labels и оценить фильтрацию'
    )
    parser.add_argument('--initial-train-csv', type=Path, required=True,
                        help='CSV train-части initial/community release DRTiD')
    parser.add_argument('--clean-root', type=Path,
                        default=PROJECT_DIR / 'data' / 'drtid' / 'source' / 'DRTiD',
                        help='Корень официального экспертно проверенного DRTiD')
    parser.add_argument('--images-dir', type=Path, default=None)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--eval-epochs', type=int, default=30)
    parser.add_argument('--cor-rate', type=float, default=0.1,
                        help='Искусственные дополнительные примеры DynaCor')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.eval_epochs) < 1:
        parser.error('batch size и число эпох должны быть положительными')
    if not 0 <= args.cor_rate < 1:
        parser.error('--cor-rate должен быть в диапазоне [0, 1)')

    py = sys.executable
    prep = [py, '-u', 'prepare_drtid.py', '--initial-train-csv', str(args.initial_train_csv),
            '--clean-root', str(args.clean_root), '--seed', str(args.seed)]
    if args.images_dir:
        prep.extend(['--images-dir', str(args.images_dir)])
    run_step('1/3 · Подготовка DRTiD', prep)

    run_step('2/3 · DynaCor на реальных community labels', [
        py, '-u', 'main.py', '--dataset', 'drtid', '--net', 'resnet50',
        '--noise_type', 'real', '--noise_rate', '0', '--cor_rate', str(args.cor_rate),
        '--batch_size', str(args.batch_size), '--num_epochs', str(args.epochs),
        '--num_workers', str(args.num_workers), '--seed', str(args.seed),
        '--random_state', str(args.seed),
    ])

    run_step('3/3 · Обучение на оставшихся и проверка на held-out test', [
        py, '-u', 'retrain_clean_bloodmnist.py', '--dataset', 'drtid', '--net', 'resnet50',
        '--mask_path', str(MASK_PATH), '--batch_size', str(args.batch_size),
        '--epochs', str(args.eval_epochs), '--num_workers', str(args.num_workers),
    ])


if __name__ == '__main__':
    main()
