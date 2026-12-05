
import argparse
import random
import json
import torchvision
import os

import numpy as np
import torch

from models import *
import torch.backends.cudnn as cudnn
import torch.optim as optim


from torch.utils.data import DataLoader
from datasets.dynamics import cluster_dataset
from torch.optim.lr_scheduler import  CosineAnnealingLR, MultiStepLR

from datasets.cifar import cifar_dataset_noisy, cifar_dataset_noisy_clip, cifar_dataset_noisy_resnet
from datasets.dynamics import  cluster_dataset
from utils import *
from sklearn.metrics import f1_score
import datasets.cifar as Data_cifar
import clip
from torchvision.transforms import Compose, ToTensor, Normalize
from PIL import Image, ImageOps



def load_args():

    parser = argparse.ArgumentParser(description='corrupted augmentation - record learning dynamics & fully supervised learning')
    
    parser.add_argument('--dataset', type=str, default='cifar10', help='cifar10, cifar100')
    parser.add_argument('--net', type=str, default='clip', help='resnet34, clip')
    parser.add_argument('--noise_type', type=str, default='sym', choices=['clean', 'sym', 'asym', 'instance', 'real', 'human_aggre', 'human_worst','human_one', 'human_two', 'human_three', 'human_noisy100']) #


    parser.add_argument('--noise_rate', type=float, default=0.6)
    parser.add_argument('--cor_rate', type=float, default=0.10)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--random_state', type=int, default=None)
    
    parser.add_argument('--cfg_file', type=str, default="./presets.json" )


    args = parser.parse_args()
    with open(args.cfg_file, "r") as f:
        jsonFile = json.load(f)

    args = update_args(args, jsonFile)

    return args



def get_features_labels(net, loader, use_cuda=True):

    net.eval()
    features_list, labels_list = [], []
    with torch.no_grad():
        for data in loader:
            images, labels = data
            if use_cuda:
                images, labels = images.cuda(), labels.cuda()
            features = net.encode_image(images)
            features_list.append(features.detach().cpu().numpy())
            labels_list.append(labels.detach().cpu().numpy())
    features = np.squeeze(np.concatenate(features_list))
    labels = np.concatenate(labels_list)
    return features, labels



def generate_clip_rep(args, file_name):
    print("Generating image representation for clip model")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load('ViT-B/32', device, jit=False)  # RN50, RN101, RN50x4, ViT-B/32
    
    saved = {}
    for k, v in args.transforms.items():
        transform = getattr(Data_cifar, v)

        if k == 'test':
            train_bool = False
        else:
            train_bool = True

        if args.dataset == 'cifar10':
            dataset = torchvision.datasets.CIFAR10(root=args.root_dir, train=train_bool, download=True, transform=transform)
        elif args.dataset == "cifar100":
            dataset = torchvision.datasets.CIFAR100(root=args.root_dir, train=train_bool, download=True, transform=transform)

        loader = DataLoader(dataset=dataset, batch_size=512, shuffle=False, num_workers=args.num_workers)
        features, labels = get_features_labels(model, loader)

        saved[k]=[features, labels]
    with open(file_name,"wb") as f1:
        pickle.dump(saved, f1) # {'orginal_train':[featues, labels], orginal_test':[featues, labels], 'cor': [features, labels]}
    print(f'Clip respresntions of original/corrupted {args.dataset} images are saved at: {file_name}')


def generate_resnet_rep_for_cor(args,  file_name, crop_size=4):
    print("Generating image representation for resnet")
    transform_10_none = Compose(
    [
        ToTensor(),
        Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ]
    )
    transform_100_none = Compose(
    [
        ToTensor(),
        Normalize((0.507, 0.487, 0.441), (0.267, 0.256, 0.276)),
    ]
)

    if args.dataset == 'cifar10':
        dataset = torchvision.datasets.CIFAR10(root=args.root_dir, train=True, download=True, transform=transform_10_none)
    elif args.dataset == "cifar100":
        dataset = torchvision.datasets.CIFAR100(root=args.root_dir, train=True, download=True, transform=transform_100_none)

    
    
    data_arr = dataset.data #num_data x 32 x 32 x 3
    data_arr_t =[]
    for i in range(data_arr.shape[0]):
        img = Image.fromarray(data_arr[i])
        img_crop = ImageOps.crop(img, crop_size)
        img_resize = ImageOps.fit(img_crop, (32,32))
        data_arr_t.append(np.array(img_resize))

    data_arr_t = np.stack(data_arr_t)
    assert data_arr.shape == data_arr_t.shape
    assert data_arr.max() == data_arr_t.max()
    assert data_arr.min() == data_arr_t.min()

    with open(file_name,"wb") as f1:
        pickle.dump(data_arr_t, f1)

def _build_datasets(args):
    """Выбор train/test датасета по args.dataset и args.net."""
    if args.dataset == 'drtid':
        if args.net == 'clip':
            raise ValueError('Для DRTiD в этом pipeline используется ResNet50, не CLIP.')
        from datasets.drtid import drtid_dataset_noisy
        train_dataset = drtid_dataset_noisy(
            dataset='drtid', root_dir=args.root_dir, mode='train',
            transform=args.transforms, noise_type=args.noise_type,
            noise_rate=args.noise_rate, noise_file=args.label_file_path,
            cor_rate=args.cor_rate, random_state=args.random_state,
        )
        # During dynamics, select/check against validation; the held-out test is
        # evaluated only by the post-filter retraining script.
        test_dataset = drtid_dataset_noisy(
            dataset='drtid', root_dir=args.root_dir, mode='val',
            transform=args.transforms,
        )
        args.num_org_samples = train_dataset.num_data
        args.num_samples = len(train_dataset)
        return train_dataset, test_dataset
    if args.dataset == 'dermamnist':
        if args.net == 'clip':
            raise ValueError('Для DermaMNIST в этом pipeline используется ResNet50.')
        from datasets.dermamnist import dermamnist_dataset_noisy
        train_dataset = dermamnist_dataset_noisy(
            dataset='dermamnist', root_dir=args.root_dir, mode='train',
            transform=args.transforms, noise_type=args.noise_type,
            noise_rate=args.noise_rate, noise_file=args.label_file_path,
            cor_rate=args.cor_rate, random_state=args.random_state,
        )
        # Validation drives dynamics diagnostics; held-out test is reserved for
        # the final post-filter classifier evaluation.
        val_dataset = dermamnist_dataset_noisy(
            dataset='dermamnist', root_dir=args.root_dir, mode='val',
            transform=args.transforms, cor_rate=0,
        )
        args.num_org_samples = train_dataset.num_data
        args.num_samples = len(train_dataset)
        return train_dataset, val_dataset
    if args.dataset == 'breast_us':
        if args.net == 'clip':
            from datasets.breast_us import breast_us_dataset_noisy_clip
            train_dataset = breast_us_dataset_noisy_clip(
                dataset='breast_us', root_dir=args.root_dir, mode='train',
                transform=args.transforms,
                noise_type=args.noise_type, noise_rate=args.noise_rate,
                noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
                clip_rep_path=args.clip_rep_path,
            )
            test_dataset = breast_us_dataset_noisy_clip(
                dataset='breast_us', root_dir=args.root_dir, mode='test',
                transform=args.transforms,
                clip_rep_path=args.clip_rep_path,
            )
        else:
            from datasets.breast_us import breast_us_dataset_noisy
            train_dataset = breast_us_dataset_noisy(
                dataset='breast_us', root_dir=args.root_dir, mode='train',
                transform=args.transforms,
                noise_type=args.noise_type, noise_rate=args.noise_rate,
                noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
            )
            test_dataset = breast_us_dataset_noisy(
                dataset='breast_us', root_dir=args.root_dir, mode='test',
                transform=args.transforms,
            )

        args.num_org_samples = train_dataset.num_data
        args.num_samples = train_dataset.num_data + int(train_dataset.num_data * args.cor_rate)
    elif args.dataset == 'bloodmnist':
        if args.net == 'clip':
            from datasets.bloodmnist import bloodmnist_dataset_noisy_clip
            train_dataset = bloodmnist_dataset_noisy_clip(
                dataset='bloodmnist', root_dir=args.root_dir, mode='train',
                transform=args.transforms,
                noise_type=args.noise_type, noise_rate=args.noise_rate,
                noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
                clip_rep_path=args.clip_rep_path,
            )
            test_dataset = bloodmnist_dataset_noisy_clip(
                dataset='bloodmnist', root_dir=args.root_dir, mode='test',
                transform=args.transforms,
                clip_rep_path=args.clip_rep_path,
            )
        else:
            from datasets.bloodmnist import bloodmnist_dataset_noisy
            train_dataset = bloodmnist_dataset_noisy(
                dataset='bloodmnist', root_dir=args.root_dir, mode='train',
                transform=args.transforms,
                noise_type=args.noise_type, noise_rate=args.noise_rate,
                noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
            )
            test_dataset = bloodmnist_dataset_noisy(
                dataset='bloodmnist', root_dir=args.root_dir, mode='val',
                transform=args.transforms,
            )

        args.num_org_samples = train_dataset.num_data
        args.num_samples = len(train_dataset)
        return train_dataset, test_dataset
    elif args.dataset == 'pathmnist':
        if args.net == 'clip':
            from datasets.pathmnist import pathmnist_dataset_noisy_clip
            train_dataset = pathmnist_dataset_noisy_clip(
                dataset='pathmnist', root_dir=args.root_dir, mode='train',
                transform=args.transforms,
                noise_type=args.noise_type, noise_rate=args.noise_rate,
                noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
                clip_rep_path=args.clip_rep_path,
            )
            test_dataset = pathmnist_dataset_noisy_clip(
                dataset='pathmnist', root_dir=args.root_dir, mode='test',
                transform=args.transforms,
                clip_rep_path=args.clip_rep_path,
            )
        else:
            from datasets.pathmnist import pathmnist_dataset_noisy
            train_dataset = pathmnist_dataset_noisy(
                dataset='pathmnist', root_dir=args.root_dir, mode='train',
                transform=args.transforms,
                noise_type=args.noise_type, noise_rate=args.noise_rate,
                noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
            )
            test_dataset = pathmnist_dataset_noisy(
                dataset='pathmnist', root_dir=args.root_dir, mode='test',
                transform=args.transforms,
            )

        args.num_org_samples = train_dataset.num_data
        args.num_samples = len(train_dataset)
        return train_dataset, test_dataset
    elif args.dataset in ('cifar10', 'cifar100'):
        if args.net == 'clip':
            train_dataset = cifar_dataset_noisy_clip(
                dataset=args.dataset, root_dir=args.root_dir, mode='train',
                transform=args.transforms, noise_type=args.noise_type,
                noise_rate=args.noise_rate, noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
                clip_rep_path=args.clip_rep_path,
            )
            test_dataset = cifar_dataset_noisy_clip(
                dataset=args.dataset, root_dir=args.root_dir, mode='test',
                transform=args.transforms, clip_rep_path=args.clip_rep_path,
            )
        else:
            train_dataset = cifar_dataset_noisy_resnet(
                dataset=args.dataset, root_dir=args.root_dir, mode='train',
                transform=args.transforms, noise_type=args.noise_type,
                noise_rate=args.noise_rate, noise_file=args.label_file_path,
                cor_rate=args.cor_rate, random_state=args.random_state,
                img_data_path=args.modified_traindata_path,
            )
            test_dataset = cifar_dataset_noisy(
                dataset=args.dataset, root_dir=args.root_dir, mode='test',
                transform=args.transforms,
            )
    else:
        raise ValueError(f"Неизвестный датасет: {args.dataset}")

    return train_dataset, test_dataset

def build_classifier(args):
    train_dataset, test_dataset = _build_datasets(args)

    # ─── Модель ───
    if 'resnet' in args.net:
        if '50' in args.net:
            # Use the standard ImageNet-style ResNet50 for 224x224 medical images.
            # The project-defined ResNet50 keeps CIFAR-sized feature maps and is
            # prohibitively expensive at this resolution.
            model = torchvision.models.resnet50(
                weights=None,
                num_classes=args.num_classes,
            )
        elif '18' in args.net:
            model = ResNet18(args.num_classes)
        else:
            model = ResNet34(args.num_classes)
        model = torch.nn.DataParallel(model).cuda()
    elif args.net == 'clip':
        model = MLP([512, 512], args.num_classes).cuda()
    else:
        raise ValueError(f"Неизвестная архитектура: {args.net}")

    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        dataset=test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
    )

    if args.lr_scheduler == 'multi':
        # assert args.num_epochs > 90
        if args.num_epochs > 90:
            milestones = [50, 60, 70, 80, 90]
        else:
            # Для 20 эпох: снижаем LR на 10-й и 15-й эпохах
            milestones = [int(args.num_epochs * 0.5), int(args.num_epochs * 0.75)]
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.01)
    elif args.lr_scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=3e-7)
    else:
        raise NotImplementedError("scheduler not implemented")

    return model, optimizer, train_loader, test_loader, scheduler


def train_classifier(args, net, optimizer, dataloader, recorder):

    CEloss = nn.CrossEntropyLoss()
    net.train()
    for inputs, label, index in dataloader:
        inputs = inputs.cuda()
        label = label.cuda() 
        optimizer.zero_grad()
        outputs = net(inputs)

        record_dynamics(index,  outputs.cpu().data, label.cpu().data, recorder, args.num_classes)
        
        loss = CEloss(outputs, label)
        loss.backward()
        optimizer.step()

def eval_classifier(net, loader):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, label in loader:
            data, label = Variable(data).cuda(), Variable(label).cuda()
            out = net(data)
            _, predicted = torch.max(out.data, dim=1)
            total += label.shape[0]
            correct += (predicted == label).sum().item()
    return correct / total



def generate_dynamics(args, saving_dynamics=True):
    
    torch.multiprocessing.set_sharing_strategy('file_system')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    net, optimizer, train_loader, test_loader, scheduler = build_classifier(args)

    cudnn.benchmark = True

    recorder = [[] for _ in range(args.num_samples)]# recorder for training history of all samples
    best_acc = 0
    
    for epoch in range(args.num_epochs):
        # print("|Dynamics| epoch:%d" % epoch)
        train_classifier(args, net, optimizer, train_loader, recorder)
        scheduler.step()

        acc = eval_classifier(net, test_loader)

        if acc > best_acc:
            best_acc = acc

        print(f"|Dynamics| Epoch[{epoch+1:0>3}/{args.num_epochs:0>3}], best acc:{best_acc:.2%}, acc:{acc:.2%}")

    # ─── AUM Baseline ───
    from utils import calculate_aum_from_dynamics
    from sklearn.metrics import f1_score

    aum_scores = calculate_aum_from_dynamics(recorder)

    # Истина: 1 = шумный, 0 = чистый
    if hasattr(train_loader.dataset, 'train_noisy_label'):
        noisy_labels = np.array(train_loader.dataset.train_noisy_label)
        clean_labels = np.array(train_loader.dataset.train_label)
        noise_or_not = (noisy_labels != clean_labels).astype(int)

        # Порог по фактической доле шумных меток в исходном и corrupt наборах.
        threshold = np.quantile(aum_scores, noise_or_not.mean())
        pred_noisy = (aum_scores <= threshold).astype(int)

        aum_f1 = f1_score(noise_or_not, pred_noisy)
        print(f"\n{'=' * 60}")
        print(f" AUM Baseline: F1 = {aum_f1:.4f}")
        print(f"{'=' * 60}\n")

    record_all = save_dynamics(recorder, train_loader, args.dynamics_path, saving_dynamics)
    return record_all
      


def train_cluster(args, net, optimizer, loader, L):
    net.train()
    l_cluster = 0.0
    l_sim = 0.0
    L_cos = torch.nn.CosineEmbeddingLoss()
    num_sim_total = 0
    for data, noise_label, cor_label, idx in loader:
        data, noise_label, cor_label, idx = Variable(data).cuda(), Variable(noise_label).cuda(), Variable(cor_label).cuda(), idx.cuda()
        z = net(data)
        
        dist = net.cos_similarity(z)  # N x 2
        
        q = net.get_q(dist)
        p = net.target_distribution(q.data)

        loss_cluster =  F.kl_div(q.log(), p, reduction='batchmean') # N
        

        ## sim loss
        if args.cor_rate > 0 :
            q0 =q[:,0].detach().cpu().numpy()
            noise_pred_bool = q0 > 0.5
            noise_pred_idx = idx.cpu().numpy()[noise_pred_bool]
            clean_pred_idx = idx.cpu().numpy()[~noise_pred_bool]

            
            org_n_pred = torch.from_numpy(np.intersect1d(L.org, noise_pred_idx)).to(args.device)
            cor_n_pred = torch.from_numpy(np.intersect1d(L.cor, noise_pred_idx)).to(args.device)
            org_c_pred = torch.from_numpy(np.intersect1d(L.org, clean_pred_idx)).to(args.device)
            cor_c_pred = torch.from_numpy(np.intersect1d(L.cor, clean_pred_idx)).to(args.device)


            if org_n_pred.shape[0] * cor_n_pred.shape[0] * org_c_pred.shape[0] * cor_c_pred.shape[0] > 0:               
                
                num_sim_data = org_n_pred.shape[0] + cor_n_pred.shape[0] + org_c_pred.shape[0] + cor_c_pred.shape[0]

                z_org_n_pred = torch.index_select(z, 0,  get_idx_of_idx(idx, org_n_pred, args.device))
                z_org_c_pred = torch.index_select(z, 0, get_idx_of_idx(idx, org_c_pred, args.device))
                z_cor_n_pred = torch.index_select(z, 0,  get_idx_of_idx(idx, cor_n_pred, args.device))
                z_cor_c_pred = torch.index_select(z, 0, get_idx_of_idx(idx, cor_c_pred, args.device))


                l_noise = L_cos(torch.mean(z_org_n_pred, dim=0), torch.mean(z_cor_n_pred, dim=0), torch.tensor(1.).to(args.device))
                l_clean = L_cos(torch.mean(z_org_c_pred, dim=0), torch.mean(z_cor_c_pred, dim=0), torch.tensor(1.).to(args.device))
                loss_sim = (l_noise + l_clean)/2 

            
            elif org_n_pred.shape[0] * cor_n_pred.shape[0] > 0:
                num_sim_data = org_n_pred.shape[0] + cor_n_pred.shape[0]            
                
                z_org_n_pred = torch.index_select(z, 0,  get_idx_of_idx(idx, org_n_pred, args.device))
                z_cor_n_pred = torch.index_select(z, 0,  get_idx_of_idx(idx, cor_n_pred, args.device))

                l_noise = L_cos(torch.mean(z_org_n_pred, dim=0), torch.mean(z_cor_n_pred, dim=0), torch.tensor(1.).to(args.device))

                loss_sim = l_noise  

            
            else:
                loss_sim=0
                num_sim_data = 0

        else:
            loss_sim = 0
            num_sim_data = 0

        loss = loss_cluster + args.alpha * loss_sim 

        optimizer.zero_grad()  
        loss.backward() 
        optimizer.step()
        num_data = data.shape[0]
        l_cluster += loss_cluster.item() * num_data   

        if type(loss_sim) != int:
            l_sim += loss_sim.item() 

        num_sim_total += num_sim_data
    
    if num_sim_total > 0:
        avg_l_sim = l_sim/num_sim_total
    else:
        avg_l_sim = 0

    return l_cluster/len(loader.dataset), avg_l_sim


def eval_basedon_pair(args, net, loader, L):
    net.eval()
    q0 = []
    with torch.no_grad():
        for data, noise_label, cor_label, _  in loader:
            data = Variable(data).cuda()

            z = net(data) 
            dist_sq = torch.sum(torch.pow(z.unsqueeze(1) - net.centers, 2), 2)  # N x 2
            q = net.get_q(dist_sq)

            q0.append(q[:, 0])
    q0 = torch.cat(q0, dim=0).cpu().numpy()
    
    noise_pred_bool = q0 > 0.5
    pred = noise_pred_bool.astype(int)
    
    if args.cor_rate == 0:
        metric = 0
        return metric, pred
    
    else:
        # Paper validation metric: compare noisy-cluster probabilities for
        # predicted-noisy augmented examples and predicted-clean original ones.
        # This uses only the known original/corrupted split and current model
        # assignments; it does not inspect the ground-truth noise flags.
        cor_noisy_probs = q0[L.cor][q0[L.cor] > 0.5]
        org_clean_probs = q0[L.org][q0[L.org] <= 0.5]

        if len(cor_noisy_probs) > 0 and len(org_clean_probs) > 0:
            n_mean = np.mean(cor_noisy_probs)
            c_mean = np.mean(org_clean_probs)
            metric = (n_mean - c_mean)**2
        else:
            metric = 0

    return metric, pred


def run_clustering(args, recorder):
    setup_seed(args.seed)

    dynamics, class_label_clean, class_label_noise, logit_idx = load_dynamics(recorder)

    # ═══════════════════════════════════════════════════════════
    # BASELINES: SimiFeat-V и Avg.Encoder (только для CLIP-фич)
    # ═══════════════════════════════════════════════════════════
    if args.clip_rep_path is not None and os.path.exists(args.clip_rep_path):
        from sklearn.metrics import f1_score
        from sklearn.metrics.pairwise import euclidean_distances
        from sklearn.neighbors import NearestNeighbors
        import pickle

        # ─── Загружаем CLIP-фичи ───
        with open(args.clip_rep_path, 'rb') as f:
            clip_reps = pickle.load(f)
        train_feats = clip_reps['train'][0]
        train_labels = np.array(clip_reps['train'][1])

        # ─── Истина: 1 = шумный, 0 = чистый (только оригиналы) ───
        n_org = min(len(train_feats), args.num_org_samples)
        noise_or_not_org = (
                np.array(class_label_clean[:n_org]) != np.array(class_label_noise[:n_org])
        ).astype(int)

        print(f"\n[baselines] n_org={n_org}, "
              f"noise_rate={noise_or_not_org.mean():.3f}")

        # ─── SimiFeat-V: kNN по CLIP-фичам ───
        K = 20
        nn = NearestNeighbors(n_neighbors=K + 1).fit(train_feats)
        _, indices = nn.kneighbors(train_feats)

        same_label_ratio = np.array([
            (train_labels[indices[i, 1:]] == train_labels[i]).mean()
            for i in range(len(train_feats))
        ])

        # Низкая доля = шумный
        threshold_sf = np.quantile(same_label_ratio, 0.4)
        pred_noisy_sf = (same_label_ratio <= threshold_sf).astype(int)

        sf_f1 = f1_score(noise_or_not_org, pred_noisy_sf[:n_org])
        print(f"{'=' * 60}")
        print(f" SimiFeat-V Baseline: F1 = {sf_f1:.4f}")
        print(f"{'=' * 60}")

        # ─── Avg.Encoder: расстояние до центроида класса ───
        centroids = np.stack([
            train_feats[train_labels == c].mean(axis=0)
            for c in range(args.num_classes)
        ])

        distances = np.array([
            euclidean_distances(
                train_feats[i:i + 1],
                centroids[train_labels[i]:train_labels[i] + 1]
            )[0, 0]
            for i in range(len(train_feats))
        ])

        threshold_avg = np.quantile(distances, 0.6)
        pred_noisy_avg = (distances >= threshold_avg).astype(int)

        avg_f1 = f1_score(noise_or_not_org, pred_noisy_avg[:n_org])
        print(f"{'=' * 60}")
        print(f" Avg.Encoder Baseline: F1 = {avg_f1:.4f}")
        print(f"{'=' * 60}\n")
    else:
        print("\n[baselines] Пропущено: нет CLIP-фич (args.clip_rep_path is None)\n")

    # ─── ДАЛЬШЕ ИДЕТ СТАНДАРТНЫЙ КОД DYNAcor ───
    # Clustering receives only the known augmentation split. Do not pass the
    # original noisy/clean-label comparison into its training or selection path.
    num_total = len(class_label_clean)
    cor_label = np.zeros(num_total, dtype=np.int64)
    cor_label[args.num_org_samples:] = 1
    cluster_targets = np.zeros(num_total, dtype=np.int64)
    L = lable_inform(cor_label, cluster_targets, logit_idx)

    dataset = cluster_dataset(dynamics, cluster_targets.tolist(), cor_label.tolist())
    org_loader = get_loader(dataset, 'original', shuffle=False, num_workers=args.num_workers)
    cor_loader = get_loader(dataset, 'corrupt', shuffle=False, num_workers=args.num_workers)
    all_loader_for_eval = get_loader(dataset, 'all', shuffle=False, num_workers=args.num_workers)
    all_loader = get_loader(dataset, 'all', shuffle=True, drop_last=True, batch_size=1024, num_workers=args.num_workers)

    net = oneD_CNN_cluster(dynamics.shape[-1], dynamics.shape[1], args.rep_dim)
    net = net.cuda()
    optimizer = optim.Adam(net.parameters(), lr=0.00001, weight_decay=0.0001)

    c_noisy, c_clean = init_centroid(args, net, cor_loader, org_loader)
    net.centers.data = torch.cat((c_noisy, c_clean), dim=0).to(net.centers.device)  # 2 x emb_dim
    metric, pred = eval_basedon_pair(args, net, all_loader_for_eval, L)
    # The initial state is only a fallback. For cor_rate > 0, select a trained
    # checkpoint solely by DynaCor's label-free validation metric, never by F1.
    metric_best = -np.inf
    epoch_best = 0
    best_pred = pred

    for epoch in range(1, args.num_epochs_cluster + 1):

        l_cluster, l_sim = train_cluster(args, net, optimizer, all_loader, L)

        metric, pred = eval_basedon_pair(args, net, all_loader_for_eval, L)

        if args.cor_rate == 0 or metric > metric_best:
            metric_best = metric
            epoch_best = epoch
            best_pred = pred

        print(
            f'|Clustering| {epoch}, metric:{metric:.5f}, loss_cluster:{l_cluster:.5f},'
            f' loss_sim:{l_sim:.5f}, selected_epoch:{epoch_best}, selected_metric:{metric_best:.5f}')

    # Ground-truth noise flags are used once, after selection, for a diagnostic
    # score only. They do not determine the selected epoch or saved mask.
    n_original = args.num_org_samples
    true_noise = (
        np.asarray(class_label_clean[:n_original])
        != np.asarray(class_label_noise[:n_original])
    ).astype(np.int64)
    selected_f1 = f1_score(true_noise, best_pred[:n_original])
    selection_rule = "fixed final epoch (cor_rate=0)" if args.cor_rate == 0 else "paper validation metric"
    print(f"[CLUSTER] Маска выбрана: epoch={epoch_best}, rule={selection_rule}, metric={metric_best:.5f}")
    print(f"[CLUSTER] Диагностический F1 после выбора маски: {selected_f1:.4f}")
    os.makedirs("./results", exist_ok=True)
    np.save(f"./results/dynacor_mask_{args.dataset}_{args.net}.npy", best_pred)
    print(f"[SAVE] Маска шума сохранена в ./results/dynacor_mask_{args.dataset}_{args.net}.npy")

def main(args):

    
    ######## Generation of input representations for classifier      
    if args.dataset in ('breast_us', 'bloodmnist', 'pathmnist', 'drtid', 'dermamnist'):
        args.modified_traindata_path = None
        if args.net == 'clip':
            if args.clip_rep_path is None or not os.path.exists(args.clip_rep_path):
                raise FileNotFoundError(
                    f"[breast_us] не найден CLIP-rep: {args.clip_rep_path}\n"
                    f"Сначала запусти: python prepare_clip_rep_breast_us.py"
                )
            print(f"[main] using CLIP rep: {args.clip_rep_path}")
    elif args.net == 'clip' and not os.path.exists(args.clip_rep_path):
        generate_clip_rep(args, args.clip_rep_path)
    elif 'resnet' in args.net:
        dir_path = os.path.join(args.save_dir, args.dataset, args.net)
        confirm_dir(dir_path)
        args.modified_traindata_path = os.path.join(dir_path, f'img_crop{args.resent_crop_size}.pth')
        if not os.path.exists(args.modified_traindata_path):
            generate_resnet_rep_for_cor(args, args.modified_traindata_path, args.resent_crop_size)

    ######## Generation of training dynamics

    if os.path.exists(args.dynamics_path): 
        with open(args.dynamics_path, "rb") as f1_val:
            dynamics_record = pickle.load(f1_val) 
    else:
        dynamics_record = generate_dynamics(args, saving_dynamics=True)


    ######## clustering 
    run_clustering(args, dynamics_record)



if __name__ == "__main__":
    args = load_args()

    print(args)

    main(args)

  




    
