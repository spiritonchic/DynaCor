# Learning Discriminative Dynamics with Label Corruption for Noisy Label Detection

<p align="center">   
    <a href="https://pytorch.org/" alt="PyTorch">
      <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?e&logo=PyTorch&logoColor=white" /></a>
    <a href="https://cvpr.thecvf.com/Conferences/2024" alt="Conference">
        <img src="https://img.shields.io/badge/CVPR'24-brightgreen" /></a>
</p>


This is Official Pytorch Implementation for the paper "Learning Discriminative Dynamics with Label Corruption for Noisy Label Detection". Suyeon Kim, Dongha Lee, Sukang Chae, Sanghwan Jang, Hwanjo Yu **(CVPR-24)**

The paper is available at [Link](https://arxiv.org/abs/2405.19902).

## DermaMNIST end-to-end run

Run the complete 224×224 pipeline with symmetric 20% train-label noise and
10% additional corrupted examples:

```bash
python -u run_dermamnist.py --noise-rate 0.2 --cor-rate 0.1 --batch-size 8 --epochs 100 --eval-epochs 30
```

The command downloads and prepares the official MedMNIST split, runs DynaCor
using validation for diagnostics, then trains ResNet50 on the retained train
examples. It reports held-out test accuracy, balanced accuracy, and macro-F1.
DermaMNIST contains 7 classes and uses 7,007/1,003/2,005 train/validation/test
images; its dataset license is CC BY-NC 4.0. The official 224-pixel archive is
about 1.1 GB.

<p align="center">
  <img src="https://github.com/kimsu55/DynaCor/blob/main/img/main.jpg" width="900" title="The overall framework of DynaCor">
</p>

## Run  
```
python main.py 
```

## DRTiD real-world noisy-label pipeline

The end-to-end command uses the DRTiD expert-verified release plus the initial
community-screening training annotations. DRTiD is distributed by its authors
through an application process; obtain the files from the [official repository](https://github.com/FDU-VTS/DRTiD).
Keep the expert-verified folder in `data/drtid/source/DRTiD/` with its original
`Original Images/` and `Ground Truths/DR_grade/` subfolders. The initial release
must provide the community-label training CSV, which is passed explicitly.

```bash
python -u run_drtid.py \
  --initial-train-csv "data/drtid/source/DRTiD_initial/DR_grade_Training.csv"
```

The prep script matches community and expert grades by case ID, uses the
macula-centric image once per case, and makes a stratified 80/20 train/validation
split from the expert training set. The official testing split remains held out.
The command then runs DynaCor and retrains ResNet50 on the samples retained by
the noise mask. At the end it reports validation accuracy and evaluates the
held-out test set once. Defaults follow the benchmark's 512-pixel DRTiD setting;
reduce `--batch-size` if GPU memory is insufficient.



<!-- ## Package Install

``` python  

conda create -n topexpert python=3.8

conda activate topexpert

conda install pytorch==1.8.0 torchvision==0.9.0 torchaudio==0.8.0 cudatoolkit=11.1 -c pytorch -c conda-forge

conda install -c conda-forge rdkit

conda install pytorch-geometric -c rusty1s -c conda-forge

```   -->

## Cite (Bibtex)
- If you find ``DynaCor`` useful in your research, please consider citing:

```
@inproceedings{kim2024learning,
  title={Learning Discriminative Dynamics with Label Corruption for Noisy Label Detection},
  author={Kim, Suyeon and Lee, Dongha and Kang, SeongKu and Chae, Sukang and Jang, Sanghwan and Yu, Hwanjo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={22477--22487},
  year={2024}
}
```



