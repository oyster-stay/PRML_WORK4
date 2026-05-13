# compare.py
# 画有残差 vs 无残差的对比图

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)


def plot_comparison():
    # 加载两个模型的loss数据
    # 原版loss（从训练日志手动填入）
    baseline_train = [5.7545, 4.3922, 4.0761, 4.0055, 4.1099,
                      4.2277, 4.4689, 4.6323, 4.6797, 4.7188]
    baseline_val   = [4.5882, 4.1410, 4.0227, 4.0048, 4.0443,
                      4.2232, 4.5061, 4.5338, 4.6077, 4.6823]

    # 无残差版本loss（训练完后自动读取）
    no_res_data = torch.load('losses_no_res.pt')
    no_res_train = no_res_data['train_losses']
    no_res_val   = no_res_data['val_losses']

    epochs = range(1, len(baseline_train) + 1)

    # ==========================================
    # 图1：训练Loss对比
    # ==========================================
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, baseline_train, 'o-', color='steelblue',
             linewidth=2, markersize=5, label='With Residual')
    plt.plot(epochs, no_res_train, 's--', color='tomato',
             linewidth=2, markersize=5, label='Without Residual')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # ==========================================
    # 图2：验证Loss对比
    # ==========================================
    plt.subplot(1, 2, 2)
    plt.plot(epochs, baseline_val, 'o-', color='steelblue',
             linewidth=2, markersize=5, label='With Residual')
    plt.plot(epochs, no_res_val, 's--', color='tomato',
             linewidth=2, markersize=5, label='Without Residual')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Validation Loss Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.suptitle('Residual Connection Ablation Study', fontsize=14)
    plt.tight_layout()
    plt.savefig('figures/residual_comparison.png', dpi=150)
    plt.close()
    print("保存：figures/residual_comparison.png")

    # ==========================================
    # 打印最优结果对比
    # ==========================================
    print("\n=== 实验结果对比 ===")
    print(f"有残差  - 最优验证Loss: {min(baseline_val):.4f} (Epoch {baseline_val.index(min(baseline_val))+1})")
    print(f"无残差  - 最优验证Loss: {min(no_res_val):.4f} (Epoch {no_res_val.index(min(no_res_val))+1})")
    print(f"性能差距: {min(no_res_val) - min(baseline_val):.4f}")


if __name__ == "__main__":
    plot_comparison()