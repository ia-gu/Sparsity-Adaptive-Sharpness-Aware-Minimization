import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

import os
import sys
sys.path.append('./')
import argparse
import random
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

from src.get_dataset import build_dataset
from src.model import CNNModel

import matplotlib.font_manager as fm
font_path = 'fonts/times.ttf'
fm.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Times New Roman'

def hvp_full_dataset(model, loss_fn, data_loader, v):
    device = v.device
    total_samples = len(data_loader.dataset)
    hvp = torch.zeros_like(v, device=device)

    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
        grad_vec = torch.cat([g.contiguous().view(-1) for g in grads])
        grad_dot_v = torch.dot(grad_vec, v)
        hvp_batch = torch.autograd.grad(grad_dot_v, model.parameters(), retain_graph=False)
        hvp_batch_vec = torch.cat([h.contiguous().view(-1) for h in hvp_batch])
        hvp += (inputs.size(0) / total_samples) * hvp_batch_vec.detach()
        torch.cuda.empty_cache()

    return hvp

def compute_hessian_spectrum(model, train_loader, num_eigenvalues=50):
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    device = next(model.parameters()).device

    loss_fn = nn.CrossEntropyLoss(reduction='mean')
    mv = lambda q: hvp_full_dataset(model, loss_fn, train_loader, q)

    k = min(num_eigenvalues, num_params)

    q = torch.randn(num_params, device=device)
    q = q / torch.norm(q)
    q_list = []
    alpha = torch.zeros(k, device=device)
    beta  = torch.zeros(k, device=device)

    for i in tqdm(range(k), desc='Lanczos iterations'):
        v = mv(q)
        alpha[i] = torch.dot(q, v)

        v = v - alpha[i] * q
        if i > 0:
            v = v - beta[i-1] * q_prev

        for qj in q_list:
            v = v - torch.dot(qj, v) * qj

        beta[i] = torch.norm(v)
        q_prev = q
        q = v / (beta[i] + 1e-12)
        q_list.append(q_prev)

    T = torch.diag(alpha) + torch.diag(beta[:-1], 1) + torch.diag(beta[:-1], -1)
    eigenvalues, _ = torch.linalg.eigh(T)
    return eigenvalues

def main(args):
    set_seed(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = CNNModel(model=args.model, classes=args.num_classes, dataset=args.dataset, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(args.weight_path, f"{args.epoch}.pth")))
    model = model.to(device)

    nonzero_params = sum((param != 0).sum().item() for param in model.parameters())
    print(f"Non-zero parameters: {nonzero_params}")

    train_dataset, _ = build_dataset(args)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=2
    )

    num_eigs = 100
    eigenvalues = compute_hessian_spectrum(model, train_loader, num_eigenvalues=num_eigs)
    eig = eigenvalues.cpu().numpy()

    os.makedirs(args.weight_path.replace(args.weight_path.split('/')[-1], os.path.join('hessian_esd', args.epoch)), exist_ok=True)

    plt.figure()
    plt.hist(eig, bins=50)
    plt.xlabel('Eigenvalue')
    plt.ylabel('Frequency')
    plt.title('Hessian Spectrum Distribution')
    plt.tight_layout()
    plt.savefig(args.weight_path.replace(args.weight_path.split('/')[-1], os.path.join('hessian_esd', args.epoch, 'hessian_esd.png')), dpi=100)
    plt.savefig(args.weight_path.replace(args.weight_path.split('/')[-1], os.path.join('hessian_esd', args.epoch, 'hessian_esd.svg')), dpi=100)

    sharpness = eig[-1] / eig[-5]
    with open(args.weight_path.replace(args.weight_path.split('/')[-1], os.path.join('hessian_esd', args.epoch, 'hessian_esd.txt')), 'a') as f:
        f.write(f"λ_max: {eig[-1]:.8f}, λ_5th: {eig[-5]:.8f}, Sharpness (λ_max / λ_5th): {sharpness:.8f}\n")
        f.write(f"Eigenvalues: {eig}\n")
    print(f"Eigenvalues: {eig}")
    print(f"λ_max: {eig[-1]:.8f}, λ_5th: {eig[-5]:.8f}")
    print(f"Sharpness (λ_max / λ_5th): {sharpness:.8f}")

def parse_args():
    parser = argparse.ArgumentParser(description='Deep Learning Model Configuration')
    parser.add_argument('--model', type=str, default='ResNet50')
    parser.add_argument('--num_classes', type=int, default=1000)
    parser.add_argument('--dataset', type=str, default='ImageNet')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--weight_path', type=str, default=None)
    parser.add_argument('--epoch', type=str, default='0')
    return parser.parse_args()

def set_seed(args):
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

if __name__ == '__main__':
    args = parse_args()
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    output_csv = args.weight_path.replace(
        os.path.basename(args.weight_path),
        os.path.join('hessian_esd', args.epoch, 'hessian_esd.txt')
    )
    if os.path.exists(output_csv):
        print('Already Calculated')
    else:
        main(args)

