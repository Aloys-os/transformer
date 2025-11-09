# 基于Transformer的英中机器翻译系统

从零实现的Transformer编码器-解码器架构，在英中翻译任务上训练并进行消融实验。

## 项目结构

```
transformer/
├── data/                     # 数据目录
│   ├── cmn.txt                   # 原始双语语料
│   ├── train.csv                 # 训练集
│   ├── validation.csv            # 验证集
│   └── test.csv                  # 测试集
├── results/                  # 实验结果
│   ├── training_curve.png        # 训练曲线图
│   ├── training_losses.txt       # 损失记录
│   └── evaluation_scores.txt     # 评估结果
├── ablation_results/         # 消融实验结果
│   ├── comparison.png            # 对比图
│   ├── comparison.txt            # 对比表格
│   └── detailed_results.json     # 详细数据
├── src/                      # 源代码
│   ├── prepare_data.py           # 数据预处理脚本
│   ├── train.py                  # 训练脚本
│   └── ablation_study.py         # 消融实验脚本
├── requirements.txt          # 依赖包列表
└── README.md                 # 项目说明
```

## 环境要求

### 硬件
- GPU：NVIDIA GPU（推荐8GB显存）
- 内存：16GB+
- CPU训练也可行（但速度很慢）

### 软件依赖

参见 `requirements.txt`：
```
torch
pandas
numpy
matplotlib
tqdm
nltk
rouge
```

## 代码复现

### 1. 安装依赖

```bash
# 创建虚拟环境
conda create -n transformer python=3.10
conda activate transformer

# 安装依赖
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

### 2. 重现实验（固定随机种子）

```bash
# 步骤1：数据预处理
python prepare_data.py

# 步骤2：训练模型（random_state=42）
python train.py

# 步骤3：消融实验（可选）
python ablation_study.py
```

**预期运行时间：**
- 主模型训练：1小时（GPU）
- 消融实验：1.5小时（6个配置）
