import os
import csv
import gzip
import pickle

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

def hessian_param_pruning(model, sparsity, criterion, train_loader, args=None):
    hessian_diag_approx = _compute_hessian_diagonal_approx(
        model, train_loader, criterion, args=args
    )
    return _prune_with_hessian_diag_approx_param(model, hessian_diag_approx, sparsity=sparsity, args=args)

def _prune_with_hessian_diag_approx_param(model, hessian_diag_list, sparsity, args=None):
    diag_scores = []; param_list = []
    for diag_tensor, param in zip(hessian_diag_list, model.parameters()):
        diag_scores.append(torch.abs(diag_tensor.view(-1))) 
        param_list.append(torch.abs(param.view(-1)))
    adjusted_scores = [h * p for h, p in zip(diag_scores, param_list)]
    diag_scores = torch.cat(diag_scores)
    adjusted_scores = torch.cat(adjusted_scores)

    num_params = adjusted_scores.numel()
    k = int(num_params * (1 - sparsity))
    if k <= 0:
        return model
    threshold = torch.topk(adjusted_scores, k, largest=True).values.min()
    prune_targets = []
    idx = 0

    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if param.requires_grad:
                param_size = param.numel()
                param_diag_score = adjusted_scores[idx : idx + param_size]
                idx += param_size
                if name != "weight":
                    continue
                mask_flat = (param_diag_score >= threshold).float()
                mask = mask_flat.view(param.shape)
                prune_targets.append((module, name, mask))


    for (module, name, mask) in prune_targets:
        prune.custom_from_mask(module, name, mask)

    return model

def _compute_hessian_diagonal_approx(
    model, dataloader, loss_fn,
    beta: float = 0.9,
    args=None
):
    device = torch.device('cuda')
    model.to(device)
    model.eval()
    hessian_avg_path = os.path.join(args.output_path, 'hessian_avg.pth')
    if os.path.exists(hessian_avg_path):
        loaded = torch.load(hessian_avg_path)
    else:
        loaded = {}

    hessian_avg = {}
    for name, p in model.named_parameters():
        if name in loaded and loaded[name].shape == p.shape:
            hessian_avg[name] = loaded[name].to(device)
        else:
            hessian_avg[name] = torch.zeros_like(p, device=device)

    hessian_diag = {name: torch.zeros_like(p, device=device)
                    for name, p in model.named_parameters()}
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            total_samples += inputs.size(0)

            with torch.enable_grad():
                outputs = model(inputs)
                loss = loss_fn(outputs, targets)

            model.zero_grad()
            loss.backward()

            for name, p in model.named_parameters():
                if p.grad is not None:
                    nonzero = p.data != 0
                    hessian_diag[name][nonzero] += (p.grad.data[nonzero] ** 2)

    for name in hessian_diag:
        hessian_diag[name] /= float(total_samples)

    with torch.no_grad():
        for name in hessian_avg:
            hessian_avg[name] = beta * hessian_avg[name] + (1.0 - beta) * hessian_diag[name]

    torch.save(hessian_avg, hessian_avg_path)
    return list(hessian_diag.values())