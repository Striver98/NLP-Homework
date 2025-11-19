# 编写代码，利用前馈神经⽹络、循环神经⽹络和自注意⼒机制⽹络对比语⾔模型的困惑度，数据为附件文件，最后1000句作为验证集，其余作为训练集
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import jieba
from collections import Counter
import math
from tqdm import tqdm
import random

def count_parameters(model):
    """计算模型的可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 1.配置和准备
# 设置随机种子以确保结果可复现
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed) 

set_seed(42)

# 检测设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
print(f"Using device: {DEVICE}")

# 定义超参数
FILE_PATH = 'news.2017.zh.shuffled.deduped'
CONTEXT_SIZE = 10  # FFNN的上下文窗口大小 / RNN和Transformer的序列长度
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
BATCH_SIZE = 128
EPOCHS = 5 # 为了快速演示，只设置5个epoch。实际应用中可能需要更多。
LEARNING_RATE = 0.001
VOCAB_SIZE_LIMIT = 10000 # 限制词汇表大小，防止内存溢出

# 2.数据预处理
# 读取数据
def read_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    return [line.strip() for line in lines]

data = read_data(FILE_PATH)

train_data = data[:-1000]
val_data = data[-1000:]
print(f"Training samples: {len(train_data)}, Validation samples: {len(val_data)}")

# 构建词汇表
def build_vocab(sentences, vocab_size):
    words = []
    for sentence in sentences:
        words.extend(jieba.lcut(sentence))
    most_common = Counter(words).most_common(vocab_size - 2)  # 留出两个位置给<unk>和<pad>
    idx_to_word = ['<pad>', '<unk>'] + [word for word, _ in most_common]
    word_to_idx = {word: idx for idx, word in enumerate(idx_to_word)}
    return word_to_idx, idx_to_word

word_to_idx, idx_to_word = build_vocab(train_data, VOCAB_SIZE_LIMIT)
VOCAB_SIZE = len(word_to_idx)
print(f"Vocabulary size: {VOCAB_SIZE}")

# 创建数据集类
class LanguageModelDataset(Dataset):
    def __init__(self, sentences, word_to_idx, context_size):
        self.data = []
        self.word_to_idx = word_to_idx
        self.context_size = context_size
        for sentence in sentences:
            words = jieba.lcut(sentence)
            indices = [word_to_idx.get(word, word_to_idx['<unk>']) for word in words]
            for i in range(context_size, len(indices)):
                context = indices[i-context_size:i]
                target = indices[i]
                self.data.append((context, target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        context, target = self.data[idx]
        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)

# 创建训练和验证数据集及数据加载器
train_dataset = LanguageModelDataset(train_data, word_to_idx, CONTEXT_SIZE)
val_dataset = LanguageModelDataset(val_data, word_to_idx, CONTEXT_SIZE)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# 3.定义模型
# 前馈神经网络模型
class FFNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, context_size):
        super(FFNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim) 
        self.fc1 = nn.Linear(embedding_dim * context_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x).view(x.size(0), -1) # -> (batch_size, embedding_dim * context_size)
        x = torch.relu(self.fc1(x)) # -> (batch_size, hidden_dim)
        x = self.fc2(x) # -> (batch_size, vocab_size)
        return x
    
# 循环神经网络模型
class RNNModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(RNNModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x) # -> (batch_size, context_size, embedding_dim)
        out, _ = self.rnn(x) # -> (batch_size, context_size, hidden_dim)
        out = self.fc(out[:, -1, :]) # 取最后一个时间步的输出 -> (batch_size, vocab_size)
        return out
    
# 自注意力机制模型（Transformer）
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, nhead, num_layers):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoder = PositionalEncoding(embedding_dim)
        encoder_layers = nn.TransformerEncoderLayer(embedding_dim, nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.fc = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x) * math.sqrt(EMBEDDING_DIM) # -> (batch_size, context_size, embedding_dim)
        x = self.pos_encoder(x.transpose(0, 1)) # -> (context_size, batch_size, embedding_dim)
        out = self.transformer_encoder(x) # -> (context_size, batch_size, embedding_dim)
        out = self.fc(out[-1, :, :]) # 取最后一个时间步的输出 -> (batch_size, vocab_size)
        return out

# 4.训练和评估函数
def train_model(model, train_loader, epochs, learning_rate, model_name):
    print(f"\n--- Training {model_name} ---")
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for context, target in progress_bar:
            context, target = context.to(DEVICE), target.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(context)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Average Training Loss: {avg_loss:.4f}")

def evaluate_model(model, val_loader, model_name):
    print(f"--- Evaluating {model_name} ---")
    model.to(DEVICE)
    model.eval()
    total_loss = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for context, target in tqdm(val_loader, desc="Evaluating"):
            context, target = context.to(DEVICE), target.to(DEVICE)
            output = model(context)
            loss = criterion(output, target)
            total_loss += loss.item()
            
    avg_loss = total_loss / len(val_loader)
    perplexity = math.exp(avg_loss)
    
    print(f"Validation Loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
    return perplexity

# 5.主程序
if __name__ == "__main__":
    # 训练和评估前馈神经网络
    ffnn_model = FFNN(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, CONTEXT_SIZE)
    print(f"FFNN Model Parameters: {count_parameters(ffnn_model):,}")
    train_model(ffnn_model, train_loader, EPOCHS, LEARNING_RATE, "FFNN")
    ffnn_perplexity = evaluate_model(ffnn_model, val_loader, "FFNN")

    # 训练和评估循环神经网络
    rnn_model = RNNModel(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM)
    print(f"RNN Model Parameters: {count_parameters(rnn_model):,}")
    train_model(rnn_model, train_loader, EPOCHS, LEARNING_RATE, "RNN")
    rnn_perplexity = evaluate_model(rnn_model, val_loader, "RNN")

    # 训练和评估自注意力机制网络
    transformer_model = TransformerModel(VOCAB_SIZE, EMBEDDING_DIM, nhead=8, num_layers=2)
    print(f"Transformer Model Parameters: {count_parameters(transformer_model):,}")
    train_model(transformer_model, train_loader, EPOCHS, LEARNING_RATE, "Transformer")
    transformer_perplexity = evaluate_model(transformer_model, val_loader, "Transformer")

    # 输出对比结果
    print("\n--- Model Comparison ---")
    print(f"FFNN Perplexity: {ffnn_perplexity:.4f}")
    print(f"RNN Perplexity: {rnn_perplexity:.4f}")
    print(f"Transformer Perplexity: {transformer_perplexity:.4f}")