# train.py
import torch
import torch.nn as nn
from torch.optim import Adam
from config import config
from data import get_dataloaders
from transformer import Transformer
import time
import math
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，保存图片用
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

os.makedirs('figures', exist_ok=True)  # 所有图片保存到 figures 文件夹


# 1. 标签平滑损失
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


# 2. 学习率调度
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


# 3. 图1：位置编码热力图
def plot_positional_encoding(d_model=512, max_len=100):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    plt.figure(figsize=(12, 6))
    plt.imshow(pe.numpy(), aspect='auto', cmap='RdBu')
    plt.colorbar()
    plt.xlabel('Embedding Dimension')
    plt.ylabel('Position')
    plt.title('Positional Encoding Heatmap')
    plt.tight_layout()
    plt.savefig('figures/positional_encoding.png', dpi=150)
    plt.close()
    print("保存：figures/positional_encoding.png")


# 4. 图2：学习率曲线
def plot_lr_curve(lr_history):
    plt.figure(figsize=(10, 4))
    plt.plot(lr_history, color='steelblue', linewidth=1.5)
    plt.xlabel('Training Step')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule (Warmup + Decay)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/lr_schedule.png', dpi=150)
    plt.close()
    print("保存：figures/lr_schedule.png")


# 5. 图3：训练和验证Loss曲线
def plot_loss_curve(train_losses, val_losses):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, 'o-', color='steelblue',
             linewidth=2, markersize=5, label='Train Loss')
    plt.plot(epochs, val_losses, 's--', color='tomato',
             linewidth=2, markersize=5, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/loss_curve.png', dpi=150)
    plt.close()
    print("保存：figures/loss_curve.png")


# 6. 图4：注意力热力图
def plot_attention(model, src_sentence, vocab_en, vocab_de, device):
    model.eval()
    # 分词并编码
    import spacy
    spacy_en = spacy.load('en_core_web_sm')
    tokens = ['<bos>'] + [tok.text.lower() for tok in spacy_en.tokenizer(src_sentence)] + ['<eos>']
    src_ids = [vocab_en.word2idx.get(t, 0) for t in tokens]
    src = torch.tensor(src_ids).unsqueeze(0).to(device)

    with torch.no_grad():
        src_mask = model.make_src_mask(src)
        # 获取encoder第一层第一个头的注意力权重
        x = model.encoder.embedding(src) * math.sqrt(config['d_model'])
        x = model.encoder.pe(x)

        # 取第一层注意力权重
        layer = model.encoder.layers[0]
        Q = layer.self_attn.split_heads(layer.self_attn.W_Q(x))
        K = layer.self_attn.split_heads(layer.self_attn.W_K(x))
        V = layer.self_attn.split_heads(layer.self_attn.W_V(x))
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        if src_mask is not None:
            scores = scores.masked_fill(src_mask == 0, float('-inf'))
        attn_weights = torch.softmax(scores, dim=-1)  # (1, n_heads, seq, seq)

    # 画8个头的注意力
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for h in range(8):
        ax = axes[h // 4][h % 4]
        attn = attn_weights[0, h].cpu().numpy()
        im = ax.imshow(attn, cmap='Blues')
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)
        ax.set_title(f'Head {h+1}')
        plt.colorbar(im, ax=ax)

    plt.suptitle(f'Encoder Self-Attention Weights\n"{src_sentence}"', fontsize=13)
    plt.tight_layout()
    plt.savefig('figures/attention_heatmap.png', dpi=150)
    plt.close()
    print("保存：figures/attention_heatmap.png")


# 7. 图5：翻译结果展示
def translate(model, src_sentence, vocab_en, vocab_de, device, max_len=50):
    model.eval()
    import spacy
    spacy_en = spacy.load('en_core_web_sm')

    tokens = [vocab_en.word2idx.get('<bos>', 2)] + \
             [vocab_en.word2idx.get(tok.text.lower(), 0)
              for tok in spacy_en.tokenizer(src_sentence)] + \
             [vocab_en.word2idx.get('<eos>', 3)]

    src = torch.tensor(tokens).unsqueeze(0).to(device)

    with torch.no_grad():
        src_mask = model.make_src_mask(src)
        enc_out = model.encoder(src, src_mask)

        # 贪婪解码
        tgt = torch.tensor([[2]]).to(device)  # <bos>
        result = []
        for _ in range(max_len):
            tgt_mask = model.make_tgt_mask(tgt)
            dec_out = model.decoder(tgt, enc_out, src_mask, tgt_mask)
            out = model.fc_out(dec_out[:, -1, :])
            next_token = out.argmax(-1).item()
            if next_token == 3:  # <eos>
                break
            result.append(next_token)
            tgt = torch.cat([tgt, torch.tensor([[next_token]]).to(device)], dim=1)

    translated = ' '.join([vocab_de.idx2word.get(i, '<unk>') for i in result])
    return translated


def plot_translations(model, vocab_en, vocab_de, device):
    sentences = [
        "A dog is running in the park .",
        "Two men are playing football .",
        "A woman is reading a book .",
        "A child is eating an apple .",
    ]
    print("\n=== 翻译结果展示 ===")
    results = []
    for src in sentences:
        tgt = translate(model, src, vocab_en, vocab_de, device)
        print(f"EN: {src}")
        print(f"DE: {tgt}\n")
        results.append((src, tgt))

    # 画成表格图
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis('off')
    table_data = [['English (Source)', 'German (Translation)']] + \
                 [[s, t] for s, t in results]
    table = ax.table(cellText=table_data[1:],
                     colLabels=table_data[0],
                     cellLoc='left', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    plt.title('Translation Results', fontsize=13, pad=20)
    plt.tight_layout()
    plt.savefig('figures/translation_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("保存：figures/translation_results.png")


# 8. 训练一个 epoch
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


# 9. 验证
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


# 10. 主训练流程
def main():
    torch.manual_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据
    print("加载数据...")
    train_loader, val_loader, vocab_en, vocab_de = get_dataloaders(
        batch_size=config['batch_size'],
        max_len=config['max_len']
    )
    print(f"训练集 batch 数: {len(train_loader)}")
    print(f"验证集 batch 数: {len(val_loader)}")

    # 初始化模型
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

    # 先画位置编码图（不需要训练）
    print("\n绘制位置编码热力图...")
    plot_positional_encoding(d_model=config['d_model'])

    # 损失函数、优化器、调度器
    criterion = LabelSmoothingLoss(len(vocab_de), padding_idx=1, smoothing=0.1)
    optimizer = Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer, d_model=config['d_model'], warmup_steps=4000)

    # 训练循环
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
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"保存最优模型 (val_loss={val_loss:.4f})")

    # 训练完成，画图
    print("\n绘制图表...")
    plot_lr_curve(scheduler.lr_history)
    plot_loss_curve(train_losses, val_losses)
    plot_attention(model, "A dog is running in the park .", vocab_en, vocab_de, device)
    plot_translations(model, vocab_en, vocab_de, device)

    print("\n全部完成！图片保存在 figures/ 文件夹")


if __name__ == "__main__":
    main()