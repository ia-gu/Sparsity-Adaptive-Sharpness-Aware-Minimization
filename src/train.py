from tqdm import tqdm
import torch
import torch.nn.utils.prune as prune
import os
import gc
import wandb

from src.utils import SASAM
from src.prune_model import prune_model

def train(args, model, train_loader, eval_loader, criterion, device):
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    minimizer = SASAM(optimizer, model, rho=args.rho, eta=0.01, args=args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(minimizer.optimizer, args.epochs+20)

    trainer = train_epoch

    num_steps = args.epochs // args.step
    pruning_ratio = 0.0
    for epoch in range(args.epochs):
        args.current_epoch = epoch  
        args.current_pruning_ratio = pruning_ratio  
        train_loss, train_accuracy = trainer(epoch, model, train_loader, criterion, device, optimizer, args, minimizer)
        eval_loss, eval_accuracy = eval_epoch(epoch, model, criterion, eval_loader, device)
        with open(os.path.join(args.output_path, 'result.txt'), 'a') as f:
            f.write(f'Epoch: |{epoch+1}| Train_Loss: |{train_loss}| Train_Accuracy: |{train_accuracy}| Eval_Loss: |{eval_loss}| Eval_Accuracy: |{eval_accuracy}|\n')
        wandb.log({'epoch': epoch+1, 'Train_Loss': train_loss, 'Train_Accuracy': train_accuracy, 'Eval_Loss': eval_loss, 'Eval_Accuracy': eval_accuracy})
        scheduler.step()

        if ((epoch+1)%args.step)==0 and args.warmup_epochs<(epoch+1) and args.verbose:
            pruning_ratio += (args.pruning_ratio / num_steps)
            model, tmp_model = pruning(args, epoch, model, train_loader, eval_loader, criterion, pruning_ratio, device)
            if isinstance(tmp_model, torch.nn.DataParallel):
                tmp_model = tmp_model.module
            torch.save(tmp_model.state_dict(), os.path.join(args.output_path, 'ckpt', str(epoch+1)+'.pth'))
            del tmp_model
            gc.collect()
        else:
            pruning_ratio += (args.pruning_ratio / num_steps)
            model, tmp_model = pruning(args, epoch, model, train_loader, eval_loader, criterion, pruning_ratio, device)
            if isinstance(tmp_model, torch.nn.DataParallel):
                tmp_model = tmp_model.module
            torch.save(tmp_model.state_dict(), os.path.join(args.output_path, 'ckpt', 'checkpoint.pth'))
            del tmp_model
            gc.collect()

    for epoch in range(args.epochs, args.epochs+20):
        train_loss, train_accuracy = trainer(epoch, model, train_loader, criterion, device, optimizer, args, minimizer)
        eval_loss, eval_accuracy = eval_epoch(epoch, model, criterion, eval_loader, device)
        with open(os.path.join(args.output_path, 'result.txt'), 'a') as f:
            f.write(f'Epoch: |{epoch+1}| Train_Loss: |{train_loss}| Train_Accuracy: |{train_accuracy}| Eval_Loss: |{eval_loss}| Eval_Accuracy: |{eval_accuracy}|\n')
        wandb.log({'epoch': epoch+1, 'Train_Loss': train_loss, 'Train_Accuracy': train_accuracy, 'Eval_Loss': eval_loss, 'Eval_Accuracy': eval_accuracy})
        scheduler.step()
    for module in model.modules():
        if hasattr(module, 'weight_mask'):
            prune.remove(module, 'weight')
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    torch.save(model.state_dict(), os.path.join(args.output_path, 'ckpt', 'final_weight.pth'))

def train_epoch(epoch, model, loader, criterion, device, optimizer, args=None, minimizer=None):
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    progress_bar = tqdm(loader)

    for (inputs, targets) in progress_bar:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        if minimizer: 
            minimizer.ascent_step(args.current_pruning_ratio)
            criterion(model(inputs), targets).mean().backward()
            minimizer.descent_step()

        for module in model.modules():
            if hasattr(module, 'weight_mask'):
                with torch.no_grad():
                    if module.weight.grad is not None:
                        module.weight.grad *= module.weight_mask
        optimizer.step()
        for module in model.modules():
            if hasattr(module, 'weight_mask'):
                with torch.no_grad():
                    module.weight *= module.weight_mask

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        progress_bar.set_description(f'Epoch: {epoch+1} | Train_Loss: {round(train_loss/len(loader), 3)} | Train_Accuracy: {round(100.*correct/total, 3)}')

    return round(train_loss/len(loader), 3), round(100.*correct/total, 3)

def eval_epoch(epoch, model, criterion, loader, device):
    model.eval()
    eval_loss = 0
    correct = 0
    total = 0
    progress_bar = tqdm(loader)

    with torch.no_grad():
        for (inputs, targets) in progress_bar:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            eval_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            progress_bar.set_description(f'Epoch: {epoch+1} | Eval_Loss: {round(eval_loss/len(loader), 3)} | Eval_Accuracy: {round(100.*correct/total, 3)}')
    
    return round(eval_loss/len(loader), 3), round(100.*correct/total, 3)

def pruning(args, epoch, model, train_loader, eval_loader, criterion, pruning_ratio, device):
    total_params = 0
    for module in model.modules():
        if hasattr(module, 'weight'):
            non_zero_params = (module.weight != 0).sum().item()
            total_params += non_zero_params

    model, tmp_model = prune_model(args, model, criterion, train_loader, sparsity=pruning_ratio)
    total_params = 0
    for module in model.modules():
        if hasattr(module, 'weight'):
            non_zero_params = (module.weight != 0).sum().item()
            total_params += non_zero_params

    eval_loss, eval_accuracy = eval_epoch(epoch, model, criterion, eval_loader, device)
    print(f'Epoch: {epoch+1} | Pruning_Loss: {eval_loss} | Pruning_Accuracy: {eval_accuracy}')
    return model, tmp_model