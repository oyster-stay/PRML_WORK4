# Transformer 复现与残差连接消融实验

基于论文 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) 使用 PyTorch 从零复现 Transformer 模型，并在 Multi30k 英德翻译数据集上进行训练验证。在此基础上开展残差连接的消融实验，研究该设计对深层网络训练的影响。

## 项目结构

- `config.py` — 超参数配置
- `data.py` — Multi30k 数据加载与预处理
- `transformer.py` — Transformer 完整模型（含残差连接）
- `transformer_no_res.py` — Transformer 模型（去掉残差连接，消融实验用）
- `train.py` — 训练基线模型 + 生成 5 张图
- `train_no_res.py` — 训练无残差版本
- `compare.py` — 绘制残差对比图
- `figures/` — 实验生成的可视化图片

## 模型配置

遵循论文 base model 原版参数：

| 参数 | 值 |
|------|-----|
| d_model | 512 |
| d_ff | 2048 |
| 注意力头数 h | 8 |
| 编码器/解码器层数 N | 6 |
| Dropout | 0.1 |
| 总参数量 | 约 5520 万 |

## 环境依赖

```bash
pip install torch torchvision torchaudio
pip install numpy matplotlib spacy
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
```

## 使用方法

### 1. 训练基线模型（有残差连接）

```bash
python train.py
```

训练完成后会自动生成 `figures/` 文件夹下的 5 张可视化图片，并保存最优模型 `best_model.pt`。

### 2. 训练消融模型（无残差连接）

```bash
python train_no_res.py
```

### 3. 生成残差消融对比图

```bash
python compare.py
```

## 实验结果

### 基线模型训练结果

- 最优验证损失：4.0048（Epoch 4）
- 模型成功学习到英德双语之间的基本对应关系，能够生成符合语法的德语翻译。

### 残差连接消融实验

| 模型 | 最优验证损失 | 出现 Epoch |
|------|------------|-----------|
| 基线（With Residual） | 4.0048 | Epoch 4 |
| 消融（Without Residual） | 5.8436 | Epoch 8 |
| 性能差距 | +1.8388 (45.9%) | — |

实验表明，去除残差连接后模型几乎无法收敛，验证了残差连接对深层 Transformer 训练的关键作用。

## 数据集

本项目使用 [Multi30k](https://github.com/multi30k/dataset) 英德翻译数据集。运行 `data.py` 会自动从 GitHub 下载训练集与验证集。

- 训练集：29,000 句对
- 验证集：1,014 句对
- 英语词表：5,894
- 德语词表：7,854

## 训练环境

- Python 3.12
- PyTorch 2.11.0


## 作者

崔世潇 (15621261729@163.com)

23376344