# train_no_res.py
# 消融实验：训练无残差连接的 Transformer

import torch
import torch.nn as nn
from torch.optim import Adam
from config import config
from data import get_dataloaders
from transformer_no_res import Transformer  # ← 改动1：导入无残差版本
import time
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, padding_idx=1, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_val = self.smoothing / (self.vocab_size - 2)
        true_dist = torch.full_like(pred, smooth_val)
        true_dist.scatter_(1, target.unsqueeze(1), confidence)
        true_dist[:, self.padding_idx] = 0
        mask = (target != self.padding_idx)
        loss = (-true_dist * torch.log_softmax(pred, dim=-1)).sum(dim=-1)
        return loss[mask].mean()


class WarmupScheduler:
    def __init__(self, optimizer, d_model=512, warmup_steps=4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0
        self.lr_history = []

    def step(self):
        self.step_num += 1
        lr = (self.d_model ** -0.5) * min(
            self.step_num ** -0.5,
            self.step_num * self.warmup_steps ** -1.5
        )
        for p in self.optimizer.param_groups:
            p['lr'] = lr
        self.lr_history.append(lr)


def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0
    for i, (src, tgt) in enumerate(loader):
        src, tgt = src.to(device), tgt.to(device)
        tgt_input  = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        output = model(src, tgt_input)
        output = output.reshape(-1, output.size(-1))
        tgt_output = tgt_output.reshape(-1)
        loss = criterion(output, tgt_output)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        if (i + 1) % 100 == 0:
            print(f"  Step {i+1}/{len(loader)}, Loss: {loss.item():.4f}")
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input  = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            output = model(src, tgt_input)
            output = output.reshape(-1, output.size(-1))
            tgt_output = tgt_output.reshape(-1)
            loss = criterion(output, tgt_output)
            total_loss += loss.item()
    return total_loss / len(loader)


def main():
    torch.manual_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    print("加载数据...")
    train_loader, val_loader, vocab_en, vocab_de = get_dataloaders(
        batch_size=config['batch_size'],
        max_len=config['max_len']
    )

    # ← 改动2：标注这是无残差版本
    print("初始化无残差 Transformer...")
    model = Transformer(
        src_vocab_size=len(vocab_en),
        tgt_vocab_size=len(vocab_de),
        d_model=config['d_model'],
        n_heads=config['n_heads'],
        d_ff=config['d_ff'],
        n_layers=config['n_layers'],
        dropout=config['dropout']
    ).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = LabelSmoothingLoss(len(vocab_de), padding_idx=1, smoothing=0.1)
    optimizer = Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer, d_model=config['d_model'], warmup_steps=4000)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    for epoch in range(1, config['num_epochs'] + 1):
        start = time.time()
        print(f"\n=== Epoch {epoch}/{config['num_epochs']} ===")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        val_loss   = evaluate(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        elapsed = time.time() - start
        print(f"训练Loss: {train_loss:.4f} | 验证Loss: {val_loss:.4f} | 时间: {elapsed:.1f}s")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model_no_res.pt')
            print(f"✅ 保存最优模型 (val_loss={val_loss:.4f})")

    # 保存loss数据供对比图使用
    torch.save({
        'train_losses': train_losses,
        'val_losses': val_losses,
    }, 'losses_no_res.pt')
    print("\n训练完成！损失数据已保存到 losses_no_res.pt")


if __name__ == "__main__":
    main()