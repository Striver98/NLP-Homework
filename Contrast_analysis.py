import os
from collections import Counter
import re

def load_tagged_corpus(file_path, encoding='utf-8'):
    """加载已标注词性的语料文件"""
    corpus = []
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            for line in f:
                if line.strip():
                    # 解析每行的词/词性格式
                    words = [token.split('/')[0] for token in line.strip().split() if '/' in token]
                    corpus.extend(words)
    except UnicodeDecodeError:
        # 如果UTF-8解码失败，尝试使用gbk编码
        with open(file_path, 'r', encoding='gbk') as f:
            for line in f:
                if line.strip():
                    # 解析每行的词/词性格式
                    words = [token.split('/')[0] for token in line.strip().split() if '/' in token]
                    corpus.extend(words)
    return corpus

def is_chinese_word(word):
    """判断是否为中文词汇（包含中文字符且不全是数字）"""
    # 检查是否包含中文字符
    has_chinese = bool(re.search(r'[\u4e00-\u9fff]', word))
    # 检查是否为纯数字
    is_pure_digit = word.isdigit()
    # 检查是否为浮点数
    try:
        float(word)
        is_number = True
    except ValueError:
        is_number = False
    
    # 如果包含中文字符且不是纯数字，则认为是中文词汇
    return has_chinese and not is_pure_digit and not is_number

def filter_chinese_words(corpus):
    """过滤出中文词汇，去除纯数字、包含数字和包含中文数字的词汇"""
    # 中文数字字符
    chinese_digits = r'[一二三四五六七八九十百千万亿兆零壹贰叁肆伍陆柒捌玖拾佰仟万亿]'
    
    filtered_corpus = []
    for word in corpus:
        # 去除纯数字
        if word.isdigit():
            continue
        # 去除浮点数
        try:
            float(word)
            continue
        except ValueError:
            pass
        # 去除包含阿拉伯数字的词汇
        if re.search(r'\d', word):
            continue
        # 去除包含中文数字的词汇
        if re.search(chinese_digits, word):
            continue
        # 保留包含中文字符的词汇
        if re.search(r'[\u4e00-\u9fff]', word):
            filtered_corpus.append(word)
    return filtered_corpus

def calculate_word_frequency(corpus):
    """计算词频（归一化）"""
    # 过滤掉纯数字词汇
    filtered_corpus = filter_chinese_words(corpus)
    freq = Counter(filtered_corpus)
    
    # 归一化处理：将词频转换为相对频率（词频/总词数）
    total_words = len(filtered_corpus)
    normalized_freq = {word: count/total_words for word, count in freq.items()}
    
    return normalized_freq

def compare_word_frequency(freq1, freq2, top_n=50):
    """比较两个语料的词频差异（基于归一化频率）"""
    # 获取共同词汇
    common_words = set(freq1.keys()) & set(freq2.keys())
    
    # 计算词频差异
    diff_analysis = []
    for word in common_words:
        freq_diff = abs(freq1[word] - freq2[word])
        diff_analysis.append((word, freq1[word], freq2[word], freq_diff))
    
    # 按差异大小排序
    diff_analysis.sort(key=lambda x: x[3], reverse=True)
    return diff_analysis[:top_n]

def extract_new_words(corpus_freq, reference_freq, min_frequency=0.0001):
    """抽取新词：在目标语料中出现但不在参考语料中的词汇"""
    new_words = []
    for word, freq in corpus_freq.items():
        # 词频需达到最小阈值
        if freq >= min_frequency and word not in reference_freq:
            new_words.append((word, freq))
    
    # 按词频排序
    new_words.sort(key=lambda x: x[1], reverse=True)
    return new_words

def main():
    # 文件路径
    corpus_2025_path = os.path.join("corpus", "ChineseCorpus202501_pos_tagged.txt")
    corpus_1998_path = os.path.join("corpus", "ChineseCorpus199801.txt")
    
    # 加载语料
    print("正在加载2025语料...")
    corpus_2025 = load_tagged_corpus(corpus_2025_path)
    print(f"2025语料词汇总数: {len(corpus_2025)}")
    
    print("正在加载1998语料...")
    corpus_1998 = load_tagged_corpus(corpus_1998_path, encoding='gbk')
    print(f"1998语料词汇总数: {len(corpus_1998)}")
    
    # 计算词频
    print("正在计算词频...")
    freq_2025 = calculate_word_frequency(corpus_2025)
    freq_1998 = calculate_word_frequency(corpus_1998)
    
    # 比较词频差异
    print("正在比较词频差异...")
    diff_results = compare_word_frequency(freq_2025, freq_1998)
    
    # 抽取新词
    print("正在抽取2025语料中的新词...")
    new_words = extract_new_words(freq_2025, freq_1998)
    
    # 输出词频差异分析结果
    print("\n词频差异分析结果 (前50个差异最大的词汇):")
    print(f"{'词汇':<12} {'2025语料频率':<15} {'1998语料频率':<15} {'频率差异':<15}")
    print("-" * 60)
    for word, freq1, freq2, diff in diff_results:
        print(f"{word:<12} {freq1:<15.6f} {freq2:<15.6f} {diff:<15.6f}")
    
    # 输出新词抽取结果
    print("\n2025语料中的新词 (频率>=0.0001):")
    print(f"{'新词':<20} {'频率':<15}")
    print("-" * 35)
    for word, freq in new_words[:50]:  # 显示前50个新词
        print(f"{word:<20} {freq:<15.6f}")

if __name__ == "__main__":
    main()