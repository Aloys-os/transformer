#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu as sentence_bleu_score, SmoothingFunction
from rouge import Rouge

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

#英文分词
def tokenizer_en(text):
    return text.lower().split()

#中文分词
def tokenizer_zh(text):
    return list(text.strip())

#构建词汇表
def build_vocab(sentences, tokenizer, max_size=50000):
    word_freq = {}
    for sent in sentences:
        for word in tokenizer(sent):
            word_freq[word] = word_freq.get(word, 0) + 1
    
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    
    vocab = {'<unk>': 0, '<pad>': 1, '<bos>': 2, '<eos>': 3}
    for word, freq in sorted_words[:max_size-4]:
        if word not in vocab:
            vocab[word] = len(vocab)
    
    idx2word = {v: k for k, v in vocab.items()}
    return vocab, idx2word

#加载数据
print("\n加载数据...")
train_df = pd.read_csv('data/train.csv')
val_df = pd.read_csv('data/validation.csv')
test_df = pd.read_csv('data/test.csv')

print(f"训练集: {len(train_df)}")
print(f"验证集: {len(val_df)}")
print(f"测试集: {len(test_df)}")

#构建词汇表
print("\n构建词汇表...")
en_vocab, en_idx2word = build_vocab(train_df['en'].tolist(), tokenizer_en)
zh_vocab, zh_idx2word = build_vocab(train_df['zh'].tolist(), tokenizer_zh)

print(f"英文词汇表: {len(en_vocab)}")
print(f"中文词汇表: {len(zh_vocab)}")

#数据集类
class TranslationDataset(Dataset):
    def __init__(self, df, en_vocab, zh_vocab):
        self.df = df
        self.en_vocab = en_vocab
        self.zh_vocab = zh_vocab
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        en_text = str(self.df.iloc[idx]['en'])
        zh_text = str(self.df.iloc[idx]['zh'])
        
        en_tokens = ['<bos>'] + tokenizer_en(en_text) + ['<eos>']
        zh_tokens = ['<bos>'] + tokenizer_zh(zh_text) + ['<eos>']
        
        en_indices = [self.en_vocab.get(t, 0) for t in en_tokens]
        zh_indices = [self.zh_vocab.get(t, 0) for t in zh_tokens]
        
        return torch.tensor(en_indices), torch.tensor(zh_indices)

#批处理填充
def collate_fn(batch):
    src_batch, trg_batch = [], []
    for src, trg in batch:
        src_batch.append(src)
        trg_batch.append(trg)
    src_batch = pad_sequence(src_batch, padding_value=1, batch_first=True)
    trg_batch = pad_sequence(trg_batch, padding_value=1, batch_first=True)
    return src_batch, trg_batch

#缩放点积注意力
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.scale = d_k ** -0.5
    
    def forward(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)
        return output, attn

#多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = self.d_v = d_model // num_heads
        self.num_heads = num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(self.d_k)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        Q = self.w_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        if mask is not None:
            mask = mask.repeat(1, self.num_heads, 1, 1)
        
        output, attn = self.attention(Q, K, V, mask=mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_v)
        output = self.fc(output)
        return output

#前馈神经网络
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

#位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].to(x.device)
        return x

#编码器层
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        attn_output = self.self_attn(x, x, x, mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        
        ffn_output = self.ffn(x)
        x = x + self.dropout(ffn_output)
        x = self.norm2(x)
        return x

#解码器层
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, enc_output, src_mask=None, trg_mask=None):
        self_attn_output = self.self_attn(x, x, x, trg_mask)
        x = x + self.dropout(self_attn_output)
        x = self.norm1(x)
        
        cross_attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = x + self.dropout(cross_attn_output)
        x = self.norm2(x)
        
        ffn_output = self.ffn(x)
        x = x + self.dropout(ffn_output)
        x = self.norm3(x)
        return x

#编码器
class Encoder(nn.Module):
    def __init__(self, input_dim, d_model, num_heads, d_ff, num_layers, dropout):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src, src_mask=None):
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x

#解码器
class Decoder(nn.Module):
    def __init__(self, output_dim, d_model, num_heads, d_ff, num_layers, dropout):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(output_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, output_dim)
    
    def forward(self, trg, enc_output, src_mask=None, trg_mask=None):
        x = self.embedding(trg) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, trg_mask)
        output = self.fc_out(x)
        return output

#Transformer模型
class Transformer(nn.Module):
    def __init__(self, encoder, decoder, pad_idx=1):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_idx = pad_idx
    
    def make_src_mask(self, src):
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def make_trg_mask(self, trg):
        trg_pad_mask = (trg != self.pad_idx).unsqueeze(1).unsqueeze(2)
        trg_len = trg.size(1)
        trg_sub_mask = torch.tril(torch.ones((trg_len, trg_len), device=trg.device)).bool()
        trg_mask = trg_pad_mask & trg_sub_mask
        return trg_mask
    
    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_output = self.encoder(src, src_mask)
        output = self.decoder(trg, enc_output, src_mask, trg_mask)
        return output

#翻译
def translate_sentence(sentence, model, en_vocab, zh_vocab, zh_idx2word, max_len=50):
    model.eval()
    tokens = tokenizer_en(sentence)
    tokens = ['<bos>'] + tokens + ['<eos>']
    src_indices = [en_vocab.get(token, 0) for token in tokens]
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(device)
    
    src_mask = model.make_src_mask(src_tensor)
    
    with torch.no_grad():
        enc_output = model.encoder(src_tensor, src_mask)
    
    trg_indices = [zh_vocab['<bos>']]
    
    for i in range(max_len):
        trg_tensor = torch.LongTensor(trg_indices).unsqueeze(0).to(device)
        trg_mask = model.make_trg_mask(trg_tensor)
        
        with torch.no_grad():
            output = model.decoder(trg_tensor, enc_output, src_mask, trg_mask)
        
        pred_token = output.argmax(-1)[:, -1].item()
        trg_indices.append(pred_token)
        
        if pred_token == zh_vocab['<eos>']:
            break
    
    trg_tokens = [zh_idx2word.get(idx, '<unk>') for idx in trg_indices]
    if '<eos>' in trg_tokens:
        trg_tokens = trg_tokens[1:trg_tokens.index('<eos>')]
    else:
        trg_tokens = trg_tokens[1:]
    
    return ''.join(trg_tokens)

#标签平滑损失函数
class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, pad_idx, smoothing=0.1):
        super().__init__()
        self.pad_idx = pad_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.vocab_size = vocab_size
        self.criterion = nn.KLDivLoss(reduction='sum')
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.vocab_size - 2))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            true_dist[:, self.pad_idx] = 0
            mask = (target == self.pad_idx).unsqueeze(1)
            true_dist.masked_fill_(mask, 0.0)
        
        loss = self.criterion(pred, true_dist)
        mask = (target != self.pad_idx).sum().item()
        return loss / mask if mask > 0 else loss

#训练一个epoch
def train_epoch(model, dataloader, optimizer, criterion):
    model.train()
    epoch_loss = 0
    
    for src, trg in tqdm(dataloader, desc='训练'):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        
        output = model(src, trg[:, :-1])
        output_dim = output.shape[-1]
        output = output.contiguous().view(-1, output_dim)
        trg = trg[:, 1:].contiguous().view(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        
        #梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)

#验证一个epoch
def evaluate_epoch(model, dataloader, criterion):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for src, trg in dataloader:
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg[:, :-1])
            output_dim = output.shape[-1]
            output = output.contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)

#BLEU和ROUGE评估
def evaluate_bleu(model, test_df, en_vocab, zh_vocab, zh_idx2word, num_samples=None):
    model.eval()
    
    if num_samples is None:
        samples = test_df
        print(f"使用全部测试集进行评估（共{len(test_df)}个样本）")
    else:
        samples = test_df.sample(n=min(num_samples, len(test_df)), random_state=42)
        print(f"使用{len(samples)}个样本进行评估")
    
    references = []
    hypotheses = []
    all_examples = []
    
    for idx, row in tqdm(samples.iterrows(), total=len(samples), desc='翻译评估'):
        en_text = str(row['en'])
        zh_text = str(row['zh'])
        
        translation = translate_sentence(en_text, model, en_vocab, zh_vocab, zh_idx2word)
        
        smoothie = SmoothingFunction().method4
        sentence_bleu = sentence_bleu_score([list(zh_text)], list(translation), 
                                            weights=(0.25, 0.25, 0.25, 0.25), 
                                            smoothing_function=smoothie) * 100
        
        all_examples.append({
            'en': en_text, 
            'zh': zh_text, 
            'trans': translation,
            'bleu': sentence_bleu
        })
        
        references.append([list(zh_text)])
        hypotheses.append(list(translation))
    
    #计算BLEU
    smoothie = SmoothingFunction().method4
    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smoothie) * 100
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie) * 100
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie) * 100
    
    #计算ROUGE
    rouge = Rouge()
    ref_texts = [' '.join(list(r[0])) for r in references]
    hyp_texts = [' '.join(list(h)) for h in hypotheses]
    
    valid_pairs = [(r, h) for r, h in zip(ref_texts, hyp_texts) if r.strip() and h.strip()]
    if valid_pairs:
        try:
            ref_valid, hyp_valid = zip(*valid_pairs)
            rouge_scores = rouge.get_scores(list(hyp_valid), list(ref_valid), avg=True)
        except:
            rouge_scores = {'rouge-1': {'f': 0}, 'rouge-2': {'f': 0}, 'rouge-l': {'f': 0}}
    else:
        rouge_scores = {'rouge-1': {'f': 0}, 'rouge-2': {'f': 0}, 'rouge-l': {'f': 0}}
    
    #翻译示例
    sorted_examples = sorted(all_examples, key=lambda x: x['bleu'], reverse=True)
    total = len(sorted_examples)
    indices = [0, total//4, total//2, 3*total//4, total-1]
    selected_examples = [sorted_examples[i] for i in indices]
    
    #打印结果
    print("\n" + "="*80)
    print("评估结果")
    print("="*80)
    print(f"BLEU-1: {bleu1:.2f}")
    print(f"BLEU-2: {bleu2:.2f}")
    print(f"BLEU-4: {bleu4:.2f}")
    print(f"ROUGE-1: {rouge_scores['rouge-1']['f']*100:.2f}")
    print(f"ROUGE-2: {rouge_scores['rouge-2']['f']*100:.2f}")
    print(f"ROUGE-L: {rouge_scores['rouge-l']['f']*100:.2f}")
    print("="*80)
    
    print("\n翻译示例（评分从高到低）:")
    print("="*80)
    for i, ex in enumerate(selected_examples, 1):
        print(f"\n【示例 {i}】(BLEU: {ex['bleu']:.2f})")
        print(f"English:     {ex['en']}")
        print(f"Reference:   {ex['zh']}")
        print(f"Translation: {ex['trans']}")
        print("-"*80)
    
    #保存评估结果
    os.makedirs('results', exist_ok=True)
    with open('results/evaluation_scores.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("评估结果\n")
        f.write("="*80 + "\n")
        f.write(f"BLEU-1: {bleu1:.2f}\n")
        f.write(f"BLEU-2: {bleu2:.2f}\n")
        f.write(f"BLEU-4: {bleu4:.2f}\n")
        f.write(f"ROUGE-1: {rouge_scores['rouge-1']['f']*100:.2f}\n")
        f.write(f"ROUGE-2: {rouge_scores['rouge-2']['f']*100:.2f}\n")
        f.write(f"ROUGE-L: {rouge_scores['rouge-l']['f']*100:.2f}\n")
        f.write("="*80 + "\n\n")
        
        f.write("翻译示例（评分从高到低）:\n")
        f.write("="*80 + "\n")
        for i, ex in enumerate(selected_examples, 1):
            f.write(f"\n【示例 {i}】(BLEU: {ex['bleu']:.2f})\n")
            f.write(f"English:     {ex['en']}\n")
            f.write(f"Reference:   {ex['zh']}\n")
            f.write(f"Translation: {ex['trans']}\n")
            f.write("-"*80 + "\n")
    
    print("\n评估结果已保存到 results/evaluation_scores.txt")

#主函数
def main():
    #清空checkpoints
    if os.path.exists('checkpoints'):
        import shutil
        shutil.rmtree('checkpoints')
        print("已清空checkpoints文件夹")
    
    #数据加载器
    train_dataset = TranslationDataset(train_df, en_vocab, zh_vocab)
    val_dataset = TranslationDataset(val_df, en_vocab, zh_vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, collate_fn=collate_fn)
    
    #模型配置
    print("\n创建模型...")
    input_dim = len(en_vocab)
    output_dim = len(zh_vocab)
    d_model = 512
    num_heads = 8
    d_ff = 2048
    num_layers = 4
    dropout = 0.3
    
    #创建模型
    encoder = Encoder(input_dim, d_model, num_heads, d_ff, num_layers, dropout)
    decoder = Decoder(output_dim, d_model, num_heads, d_ff, num_layers, dropout)
    model = Transformer(encoder, decoder, pad_idx=1).to(device)
    
    #参数统计
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
    
    #损失函数
    criterion = LabelSmoothingLoss(vocab_size=len(zh_vocab), pad_idx=1, smoothing=0.1)
    
    #优化器
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)
    
    #学习率调度
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    
    #训练配置
    print("\n开始训练...")
    best_val_loss = float('inf')
    patience_counter = 0
    early_stop_patience = 8
    train_losses = []
    val_losses = []
    n_epochs = 100
    
    #训练循环
    for epoch in range(n_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss = evaluate_epoch(model, val_loader, criterion)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        #学习率调整
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        #模型保存
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'en_vocab': en_vocab,
                'zh_vocab': zh_vocab,
                'zh_idx2word': zh_idx2word,
                'en_idx2word': en_idx2word
            }, 'checkpoints/best_model.pth')
            print(f'Epoch {epoch+1}/{n_epochs}: 训练损失={train_loss:.4f}, 验证损失={val_loss:.4f}, LR={current_lr:.6f} [OK] 最佳模型')
        else:
            patience_counter += 1
            print(f'Epoch {epoch+1}/{n_epochs}: 训练损失={train_loss:.4f}, 验证损失={val_loss:.4f}, LR={current_lr:.6f}')
        
        #早停
        if patience_counter >= early_stop_patience:
            print(f'\n早停：验证损失连续{early_stop_patience}轮未改善')
            break
    
    #保存训练损失
    os.makedirs('results', exist_ok=True)
    with open('results/training_losses.txt', 'w', encoding='utf-8') as f:
        f.write("Epoch,训练损失,验证损失\n")
        for i, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses), 1):
            f.write(f"{i},{train_loss:.4f},{val_loss:.4f}\n")
    print("训练损失数据已保存到 results/training_losses.txt")
    
    #训练曲线可视化
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失', marker='o')
    plt.plot(val_losses, label='验证损失', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results/training_curve.png', dpi=300, bbox_inches='tight')
    print("训练曲线已保存到 results/training_curve.png")
    
    #模型加载
    print("\n加载最佳模型进行评估...")
    checkpoint = torch.load('checkpoints/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    #评估
    evaluate_bleu(model, test_df, en_vocab, zh_vocab, zh_idx2word, num_samples=None)
    
    print("\n训练完成!")

if __name__ == '__main__':
    main()
