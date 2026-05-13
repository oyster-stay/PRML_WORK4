# config.py

config = {
    # 模型结构参数（论文原版）
    'd_model': 512,
    'd_ff': 2048,
    'n_heads': 8,
    'n_layers': 6,
    'dropout': 0.1,

    # 训练参数
    'batch_size': 32,
    'num_epochs': 10,
    'learning_rate': 0.0001,
    'max_len': 100,

    # 其他
    'seed': 42,
}