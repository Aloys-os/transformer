#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import os

def prepare_data():
    """处理数据并划分为训练、验证、测试集"""
    
    # 读取cmn.txt
    english = []
    chinese = []
    
    with open('data/cmn.txt', 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                english.append(parts[0])
                chinese.append(parts[1])
    
    print(f"总数据量: {len(english)}")
    
    df = pd.DataFrame({'en': english, 'zh': chinese})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    total = len(df)
    train_size = int(total * 0.8)
    val_size = int(total * 0.1)
    
    train_df = df[:train_size]
    val_df = df[train_size:train_size+val_size]
    test_df = df[train_size+val_size:]
    
    os.makedirs('data', exist_ok=True)
    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/validation.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)
    
    print(f"训练集: {len(train_df)} -> data/train.csv")
    print(f"验证集: {len(val_df)} -> data/validation.csv")
    print(f"测试集: {len(test_df)} -> data/test.csv")

if __name__ == '__main__':
    prepare_data()

