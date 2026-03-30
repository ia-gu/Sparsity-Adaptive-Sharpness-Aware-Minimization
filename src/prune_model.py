import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

import os

from src.importance import hessian_param_pruning

def prune_model(args, model, criterion, train_loader, sparsity=0.5):
    for module in model.modules():
        if hasattr(module, 'weight_mask'):
            prune.remove(module, 'weight')

    hessian_param_pruning(model, sparsity=sparsity, criterion=criterion, train_loader=train_loader, args=args)

    torch.save(model, os.path.join(args.output_path, 'ckpt', 'checkpoint.pth'))
    tmp_model = torch.load(os.path.join(args.output_path, 'ckpt', 'checkpoint.pth'))
    os.remove(os.path.join(args.output_path, 'ckpt', 'checkpoint.pth'))
    for module in tmp_model.modules():
        if hasattr(module, 'weight_mask'):
            prune.remove(module, 'weight')

    return model, tmp_model