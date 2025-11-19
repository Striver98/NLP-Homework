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
import warnings

# 抑制来自 jieba 的 pkg_resources 弃用警告
warnings.filterwarnings("ignore", category=UserWarning, module='jieba._compat')

# --- 1. 配置和准备 ---
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 改进后的超参数
FILE_PATH = 'news.2017.zh.shuffled.deduped'
CONTEXT_SIZE = 30      # 增加上下文长度
EMBEDDING_DIM = 256    # 增加词向量维度
HIDDEN_DIM = 512       # 增加隐藏层维度
BATCH_SIZE = 512       # 增大Batch Size (4060可以轻松跑512甚至1024)
EPOCHS = 10            # 增加Epoch数，配合Scheduler
LEARNING_RATE = 0.001
VOCAB_SIZE_LIMIT = 30000 # 增加词表大小

# --- 2. 数据预处理 ---
def read_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    return [line.strip() for line in lines]

def build_vocab(sentences, vocab_size):
    words = []
    for sentence in sentences:
        words.extend(jieba.lcut(sentence))
    most_common = Counter(words).most_common(vocab_size - 2)  # 留出两个位置给<unk>和<pad>
    idx_to_word = ['<pad>', '<unk>'] + [word for word, _ in most_common]
    word_to_idx = {word: idx for idx, word in enumerate(idx_to_word)}
    return word_to_idx, idx_to_word


class LanguageModelDataset(Dataset):
    def __init__(self, sentences, word_to_idx, context_size):
        self.data = []
        self.word_to_idx = word_to_idx
        self.context_size = context_size
        unk_idx = word_to_idx['<unk>']
        pad_idx = word_to_idx['<pad>']
        
        # 预先处理数据，虽然内存占用大，但训练时读取快
        for sentence in tqdm(sentences, desc="Processing Dataset"):
            words = jieba.lcut(sentence)
            if len(words) == 0: continue
            
            indices = [word_to_idx.get(word, unk_idx) for word in words]
            
            # 改进：对于长度不足的句子或开头，进行padding，使得开头也能被预测（可选，这里简化处理，只取够长的）
            # 这里保持滑动窗口逻辑，但加入了对短句的过滤
            if len(indices) <= context_size:
                continue
                
            for i in range(context_size, len(indices)):
                context = indices[i-context_size:i]
                target = indices[i]
                self.data.append((context, target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        context, target = self.data[idx]
        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)



# --- 3. 改进后的模型定义 ---

# 3.1 FFNN: 增加BatchNorm和Dropout
class FFNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, context_size):
        super(FFNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.flatten_dim = embedding_dim * context_size
        
        self.net = nn.Sequential(
            nn.Linear(self.flatten_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), # 加速收敛
            nn.ReLU(),
            nn.Dropout(0.2),            # 防止过拟合
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, x):
        x = self.embedding(x).view(x.size(0), -1)
        return self.net(x)

# 3.2 RNN: 使用LSTM代替RNN，增加Dropout
class RNNModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=2):
        super(RNNModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # 关键改进: 使用 LSTM
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, 
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.embedding(x)
        x = self.dropout(x)
        out, (hidden, cell) = self.lstm(x)
        # 取最后一个时间步的输出
        out = out[:, -1, :] 
        out = self.fc(out)
        return out

# 3.3 Transformer: 增加Dropout和Positional Encoding的稳定性
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, nhead=8, num_layers=4):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout=0.1)
        # batch_first=False是默认的，注意维度
        encoder_layers = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=nhead, dim_feedforward=embedding_dim*4, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.fc = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        # x: (batch, context) -> (context, batch)
        x = x.transpose(0, 1) 
        src = self.embedding(x) * math.sqrt(EMBEDDING_DIM)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        # 取最后一个时间步: output[-1] -> (batch, embedding_dim)
        return self.fc(output[-1])

# --- 4. 训练函数优化 ---
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_model(model, train_loader, val_loader, epochs, learning_rate, model_name):
    print(f"\n--- Training {model_name} ---")
    print(f"Parameters: {count_parameters(model):,}")
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    # 使用 AdamW 通常比 Adam 更好
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1, verbose=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        
        for context, target in progress_bar:
            context, target = context.to(DEVICE), target.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(context)
            loss = criterion(output, target)
            loss.backward()
            
            # 梯度裁剪，防止爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = total_loss / len(train_loader)
        
        # 验证集评估
        val_loss, perplexity = evaluate_model_internal(model, val_loader)
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | PPL: {perplexity:.4f}")

def evaluate_model_internal(model, val_loader):
    model.eval()
    total_loss = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for context, target in val_loader:
            context, target = context.to(DEVICE), target.to(DEVICE)
            output = model(context)
            loss = criterion(output, target)
            total_loss += loss.item()
    avg_loss = total_loss / len(val_loader)
    return avg_loss, math.exp(avg_loss)

# --- 5. 主程序 ---
if __name__ == "__main__":
    print("Reading data...")
    data = read_data(FILE_PATH)
    train_data = data[:-1000] # 留1000条验证
    val_data = data[-1000:]
    print(f"Training samples: {len(train_data)}, Validation samples: {len(val_data)}")

    print(f"Building Vocabulary with limit {VOCAB_SIZE_LIMIT}...")
    word_to_idx, idx_to_word = build_vocab(train_data, VOCAB_SIZE_LIMIT)
    VOCAB_SIZE = len(word_to_idx)
    print(f"Final Vocabulary size: {VOCAB_SIZE}")
    
    print("Creating Datasets...")
    train_dataset = LanguageModelDataset(train_data, word_to_idx, CONTEXT_SIZE)
    val_dataset = LanguageModelDataset(val_data, word_to_idx, CONTEXT_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)
    
    # 1. FFNN
    ffnn_model = FFNN(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, CONTEXT_SIZE)
    train_model(ffnn_model, train_loader, val_loader, EPOCHS, LEARNING_RATE, "FFNN")
    

    # 2. RNN (LSTM)
    rnn_model = RNNModel(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, num_layers=2)
    train_model(rnn_model, train_loader, val_loader, EPOCHS, LEARNING_RATE, "LSTM-RNN")

    # 3. Transformer
    transformer_model = TransformerModel(VOCAB_SIZE, EMBEDDING_DIM, nhead=8, num_layers=4)
    train_model(transformer_model, train_loader, val_loader, EPOCHS, LEARNING_RATE, "Transformer")