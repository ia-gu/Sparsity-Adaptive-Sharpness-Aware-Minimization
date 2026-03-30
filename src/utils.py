import os
import numpy as np
import torch
from collections import defaultdict
from torch.optim.lr_scheduler import CosineAnnealingLR

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, max_lr):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.max_lr = max_lr
        self.current_epoch = 0
        
        self.cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=0
        )
    
    def step(self):
        self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            lr = self.max_lr * (self.current_epoch / self.warmup_epochs)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        else:
            self.cosine_scheduler.step()
    
    def get_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

class SASAM:
    def __init__(self, optimizer, model, args, rho=0.5, eta=0.01):
        self.optimizer = optimizer
        self.model = model
        self.rho = rho
        self.eta = eta
        self.args = args
        self.state = defaultdict(dict)
        self.first_epoch = True
        self.epoch_count = 0
        self.hessian_avg_list  = []
        self.hessian_avg_path = os.path.join(getattr(self.args, "output_path", "."), "hessian_avg.pth")
        self.hessian_ema_decay = 0.99
        self._initialize_hessian_ema()

    def _initialize_hessian_ema(self):
        self.hessian_avg_dict = {}
        loaded = {}
        
        if self.hessian_avg_path and os.path.exists(self.hessian_avg_path):
            try:
                loaded = torch.load(self.hessian_avg_path, map_location=next(self.model.parameters()).device)
                self.first_epoch = False
            except Exception:
                self.first_epoch = True
                loaded = {}

        for name, p in self.model.named_parameters():
            if (not self.first_epoch and name in loaded and 
                    loaded[name].shape == p.shape):
                self.hessian_avg_dict[name] = loaded[name].to(p.device)
            else:
                self.hessian_avg_dict[name] = torch.zeros_like(p)

    def _update_hessian_ema(self, grad_dict):
        if self.first_epoch:
            for name, g in grad_dict.items():
                self.hessian_avg_dict[name] = g.pow(2).clone()
            self.first_epoch = False
        else:
            for name, g in grad_dict.items():
                if name in self.hessian_avg_dict:
                    h_new = g.pow(2)
                    self.hessian_avg_dict[name] = (self.hessian_ema_decay * self.hessian_avg_dict[name] + 
                                                  (1 - self.hessian_ema_decay) * h_new)

    def save_hessian_ema(self):
        if self.hessian_avg_path:
            hessian_dict = {}
            for name, h in self.hessian_avg_dict.items():
                hessian_dict[name] = h.cpu()
            torch.save(hessian_dict, self.hessian_avg_path)

    @torch.no_grad()
    def ascent_step(self, current_pruning_ratio=0.0):
        self.hessian_avg_list  = []
        wgrads = []
        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            t_w = self.state[p].get("eps")
            if t_w is None:
                t_w = torch.clone(p).detach()
                self.state[p]["eps"] = t_w
            if 'weight' in n:
                t_w[...] = p[...]
                t_w.abs_().add_(self.eta)
                p.grad.mul_(t_w)
            wgrads.append(torch.norm(p.grad, p=2))
        wgrad_norm = torch.norm(torch.stack(wgrads), p=2) + 1.e-16

        param_idx = 0
        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            t_w = self.state[p].get("eps")
            if 'weight' in n:
                p.grad.mul_(t_w)
            eps = t_w
            eps[...] = p.grad[...]
            
            adjusted_rho = self.rho / np.sqrt(1 - current_pruning_ratio)
            
            eps.mul_(adjusted_rho / wgrad_norm)
            p.add_(eps)
            param_idx += 1
        
        self.optimizer.zero_grad()
        self.epoch_count += 1

    @torch.no_grad()
    def descent_step(self):
        for _, p in self.model.named_parameters():
            if p.grad is None:
                continue
            p.sub_(self.state[p]["eps"])
        self.optimizer.step()
        self.optimizer.zero_grad()