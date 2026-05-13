# data.py

import torch
import spacy
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import urllib.request
import os

# 1. 下载数据集
def download_multi30k():
    os.makedirs('data', exist_ok=True)
    base_url = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw/"
    files = {
        'train.en': 'train.en.gz',
        'train.de': 'train.de.gz',
        'val.en':   'val.en.gz',
        'val.de':   'val.de.gz',
    }
    import gzip
    for local_name, remote_name in files.items():
        local_path = f'data/{local_name}'
        if os.path.exists(local_path):
            print(f"已存在: {local_path}")
            continue
        url = base_url + remote_name
        gz_path = f'data/{remote_name}'
        print(f"下载: {url}")
        urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, 'rb') as f_in:
            with open(local_path, 'wb') as f_out:
                f_out.write(f_in.read())
        os.remove(gz_path)
        print(f"解压完成: {local_path}")

# 2. 分词器
spacy_en = spacy.load('en_core_web_sm')
spacy_de = spacy.load('de_core_news_sm')

def tokenize_en(text):
    return [tok.text.lower() for tok in spacy_en.tokenizer(text)]

def tokenize_de(text):
    return [tok.text.lower() for tok in spacy_de.tokenizer(text)]

# 3. 构建词表
class Vocab:
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<unk>': 0, '<pad>': 1, '<bos>': 2, '<eos>': 3}
        self.idx2word = {0: '<unk>', 1: '<pad>', 2: '<bos>', 3: '<eos>'}

    def build(self, sentences, tokenizer):
        from collections import Counter
        counter = Counter()
        for sent in sentences:
            counter.update(tokenizer(sent))
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def __len__(self):
        return len(self.word2idx)

    def encode(self, tokens):
        return [self.word2idx.get(t, 0) for t in tokens]

# 4. Dataset 类
class TranslationDataset(Dataset):
    def __init__(self, src_file, tgt_file, vocab_en, vocab_de, max_len=100):
        self.data = []
        with open(src_file, encoding='utf-8') as f_en, \
             open(tgt_file, encoding='utf-8') as f_de:
            for en, de in zip(f_en, f_de):
                en, de = en.strip(), de.strip()
                if not en or not de:
                    continue
                src_ids = [2] + vocab_en.encode(tokenize_en(en)) + [3]
                tgt_ids = [2] + vocab_de.encode(tokenize_de(de)) + [3]
                if len(src_ids) <= max_len and len(tgt_ids) <= max_len:
                    self.data.append((
                        torch.tensor(src_ids, dtype=torch.long),
                        torch.tensor(tgt_ids, dtype=torch.long)
                    ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# 5. Collate 函数（padding）
def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_batch = pad_sequence(src_batch, padding_value=1, batch_first=True)
    tgt_batch = pad_sequence(tgt_batch, padding_value=1, batch_first=True)
    return src_batch, tgt_batch

# 6. 获取数据加载器
def get_dataloaders(batch_size=32, max_len=100):
    download_multi30k()

    # 读取训练数据构建词表
    with open('data/train.en', encoding='utf-8') as f:
        train_en = f.readlines()
    with open('data/train.de', encoding='utf-8') as f:
        train_de = f.readlines()

    print("构建词表...")
    vocab_en = Vocab(min_freq=2)
    vocab_en.build(train_en, tokenize_en)
    vocab_de = Vocab(min_freq=2)
    vocab_de.build(train_de, tokenize_de)
    print(f"英语词表大小: {len(vocab_en)}")
    print(f"德语词表大小: {len(vocab_de)}")

    # 构建数据集
    train_dataset = TranslationDataset(
        'data/train.en', 'data/train.de', vocab_en, vocab_de, max_len)
    val_dataset = TranslationDataset(
        'data/val.en', 'data/val.de', vocab_en, vocab_de, max_len)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, vocab_en, vocab_de

# 测试
if __name__ == "__main__":
    train_loader, val_loader, vocab_en, vocab_de = get_dataloaders()
    src, tgt = next(iter(train_loader))
    print(f"源语言 batch shape: {src.shape}")
    print(f"目标语言 batch shape: {tgt.shape}")
    print("数据加载正常！")