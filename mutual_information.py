#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于词性标注语料库计算两类词汇之间互信息的程序
"""

import re
import math
from collections import Counter, defaultdict

def load_pos_tagged_corpus(file_path):
    """
    加载词性标注语料库
    :param file_path: 词性标注语料库文件路径
    :return: 语料库内容列表，每个元素是一篇文章的词性标注内容
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    # 按行分割，每行是一篇文章
    articles = content.split('\n')
    return articles

def parse_pos_tagged_text(text):
    """
    解析词性标注文本，提取词和词性
    :param text: 词性标注文本
    :return: 词列表和词性列表
    """
    words = []
    pos_tags = []
    
    # 按空格分割词/词性对
    tokens = text.strip().split()
    for token in tokens:
        if '/' in token:
            # 分割词和词性
            parts = token.rsplit('/', 1)  # 从右边分割，避免词中包含'/'的情况
            if len(parts) == 2:
                word, pos = parts
                if word:  # 确保词不为空
                    words.append(word)
                    pos_tags.append(pos)
    
    return words, pos_tags

def calculate_word_pos_probabilities(articles):
    """
    计算词和词性组合的概率
    :param articles: 语料库文章列表
    :return: 各种概率字典和计数器
    """
    # 统计词频、词性频、词-词性组合频
    word_counts = Counter()
    pos_counts = Counter()
    word_pos_counts = Counter()
    total_words = 0
    
    # 遍历所有文章
    for article in articles:
        words, pos_tags = parse_pos_tagged_text(article)
        total_words += len(words)
        
        # 统计词频
        word_counts.update(words)
        
        # 统计词性频
        pos_counts.update(pos_tags)
        
        # 统计词-词性组合频
        for word, pos in zip(words, pos_tags):
            word_pos_counts[(word, pos)] += 1
    
    # 计算概率
    word_probs = {word: count / total_words for word, count in word_counts.items()}
    pos_probs = {pos: count / total_words for pos, count in pos_counts.items()}
    word_pos_probs = {wp: count / total_words for wp, count in word_pos_counts.items()}
    
    return {
        'word_counts': word_counts,
        'pos_counts': pos_counts,
        'word_pos_counts': word_pos_counts,
        'word_probs': word_probs,
        'pos_probs': pos_probs,
        'word_pos_probs': word_pos_probs,
        'total_words': total_words
    }

def calculate_mi_for_pos_pairs(stats, pos1, pos2):
    """
    计算两类词性之间的互信息
    :param stats: 统计信息字典
    :param pos1: 第一类词性
    :param pos2: 第二类词性
    :return: 互信息值
    """
    # 检查词性是否存在
    if pos1 not in stats['pos_probs'] or pos2 not in stats['pos_probs']:
        return None
    
    # 计算P(pos1)和P(pos2)
    p_pos1 = stats['pos_probs'][pos1]
    p_pos2 = stats['pos_probs'][pos2]
    
    # 计算P(pos1, pos2) - 两个词性相邻的概率
    # 首先需要统计相邻词性对
    pos_bigrams = Counter()
    total_bigrams = 0
    
    # 遍历所有文章，统计相邻词性对
    for article in articles:
        _, pos_tags = parse_pos_tagged_text(article)
        for i in range(len(pos_tags) - 1):
            pos_bigrams[(pos_tags[i], pos_tags[i+1])] += 1
            total_bigrams += 1
    
    # 计算相邻词性对的概率
    pos_bigram_probs = {pb: count / total_bigrams for pb, count in pos_bigrams.items()}
    
    # 获取P(pos1, pos2)
    p_pos1_pos2 = pos_bigram_probs.get((pos1, pos2), 0)
    
    # 计算互信息: MI = log(P(pos1, pos2) / (P(pos1) * P(pos2)))
    if p_pos1 > 0 and p_pos2 > 0 and p_pos1_pos2 > 0:
        mi = math.log2(p_pos1_pos2 / (p_pos1 * p_pos2))
        return mi
    else:
        return float('-inf')  # 如果概率为0，返回负无穷

def calculate_mi_for_word_pos_pairs(stats, pos1, pos2):
    """
    计算特定词性类别之间的词互信息
    :param stats: 统计信息字典
    :param pos1: 第一类词性
    :param pos2: 第二类词性
    :return: 词对及其互信息值的列表
    """
    # 获取属于特定词性的词
    words_pos1 = [word for (word, pos), _ in stats['word_pos_counts'].items() if pos == pos1]
    words_pos2 = [word for (word, pos), _ in stats['word_pos_counts'].items() if pos == pos2]
    
    # 统计相邻词对
    word_bigrams = Counter()
    total_word_bigrams = 0
    
    # 遍历所有文章，统计相邻词对（限定词性）
    for article in articles:
        words, pos_tags = parse_pos_tagged_text(article)
        for i in range(len(words) - 1):
            # 检查相邻词是否符合指定的词性
            if pos_tags[i] == pos1 and pos_tags[i+1] == pos2:
                word_bigrams[(words[i], words[i+1])] += 1
                total_word_bigrams += 1
    
    # 计算词对概率
    word_bigram_probs = {wb: count / total_word_bigrams for wb, count in word_bigrams.items()}
    
    # 计算每个词对的互信息
    mi_values = []
    for (word1, word2), p_word1_word2 in word_bigram_probs.items():
        # 获取单个词的概率
        p_word1 = stats['word_probs'].get(word1, 0)
        p_word2 = stats['word_probs'].get(word2, 0)
        
        # 计算互信息
        if p_word1 > 0 and p_word2 > 0 and p_word1_word2 > 0:
            mi = math.log2(p_word1_word2 / (p_word1 * p_word2))
            mi_values.append(((word1, word2), mi))
    
    # 按互信息值排序
    mi_values.sort(key=lambda x: x[1], reverse=True)
    return mi_values

def get_top_pos_tags(stats, top_n=10):
    """
    获取最常见的词性标签
    :param stats: 统计信息字典
    :param top_n: 返回前N个最常见的词性
    :return: 词性列表
    """
    sorted_pos = sorted(stats['pos_counts'].items(), key=lambda x: x[1], reverse=True)
    return [pos for pos, _ in sorted_pos[:top_n]]

def main():
    """
    主函数
    """
    # 加载词性标注语料库
    corpus_path = "corpus/ChineseCorpus2025_pos_tagged.txt"
    global articles
    articles = load_pos_tagged_corpus(corpus_path)
    
    print(f"成功加载 {len(articles)} 篇文章")
    
    # 计算统计信息
    print("正在计算词和词性概率...")
    stats = calculate_word_pos_probabilities(articles)
    print(f"总词数: {stats['total_words']}")
    print(f"不同词数: {len(stats['word_counts'])}")
    print(f"不同词性数: {len(stats['pos_counts'])}")
    
    # 显示最常见的词性
    top_pos_tags = get_top_pos_tags(stats, 10)
    print("\n最常见的10个词性:")
    for i, pos in enumerate(top_pos_tags, 1):
        count = stats['pos_counts'][pos]
        prob = stats['pos_probs'][pos]
        print(f"{i:2d}. {pos:4s} : {count:6d} 次 ({prob:.4%})")
    
    # 计算词性之间的互信息
    print("\n计算词性之间的互信息...")
    pos_pairs_mi = []
    for i in range(min(5, len(top_pos_tags))):
        for j in range(i+1, min(8, len(top_pos_tags))):
            pos1, pos2 = top_pos_tags[i], top_pos_tags[j]
            mi = calculate_mi_for_pos_pairs(stats, pos1, pos2)
            if mi is not None:
                pos_pairs_mi.append(((pos1, pos2), mi))
    
    # 按互信息值排序
    pos_pairs_mi.sort(key=lambda x: x[1], reverse=True)
    
    print("\n词性对之间的互信息 (前10个):")
    print("排名  词性对        互信息值")
    print("-" * 30)
    for i, ((pos1, pos2), mi) in enumerate(pos_pairs_mi[:10], 1):
        print(f"{i:2d}    {pos1:4s} - {pos2:4s}    {mi:8.4f}")
    
    # 计算特定词性类别之间的词互信息示例
    if len(top_pos_tags) >= 2:
        pos1, pos2 = top_pos_tags[0], top_pos_tags[1]
        print(f"\n计算 '{pos1}' 和 '{pos2}' 词性之间的词互信息...")
        word_mi_values = calculate_mi_for_word_pos_pairs(stats, pos1, pos2)
        
        print(f"\n'{pos1}' -> '{pos2}' 词对互信息 (前10个):")
        print("排名  词对              互信息值")
        print("-" * 35)
        for i, ((word1, word2), mi) in enumerate(word_mi_values[:10], 1):
            print(f"{i:2d}    {word1} -> {word2:12s}  {mi:8.4f}")
    
    # 用户交互部分
    print("\n" + "="*50)
    print("用户自定义词性对互信息计算功能")
    print("="*50)
    
    while True:
        try:
            print("\n请输入两个词性标签（输入'quit'退出，输入'list'显示所有词性）:")
            user_input = input("请输入: ").strip()
            
            if user_input.lower() == 'quit':
                print("程序结束。")
                break
            elif user_input.lower() == 'list':
                print("\n所有词性标签:")
                all_pos = sorted(stats['pos_counts'].items(), key=lambda x: x[1], reverse=True)
                for i, (pos, count) in enumerate(all_pos, 1):
                    print(f"{i:3d}. {pos:6s} : {count:6d} 次")
                continue
            
            # 分割输入
            pos_list = user_input.split()
            if len(pos_list) != 2:
                print("请输入恰好两个词性标签，用空格分隔。")
                continue
            
            pos1, pos2 = pos_list[0], pos_list[1]
            
            # 计算词性对之间的互信息
            mi = calculate_mi_for_pos_pairs(stats, pos1, pos2)
            if mi is not None:
                if mi == float('-inf'):
                    print(f"\n词性对 '{pos1}' - '{pos2}' 的互信息: -∞ (概率为0)")
                else:
                    print(f"\n词性对 '{pos1}' - '{pos2}' 的互信息: {mi:.4f}")
                
                # 计算该词性对之间的词互信息
                print(f"\n计算 '{pos1}' -> '{pos2}' 词性之间的词互信息...")
                word_mi_values = calculate_mi_for_word_pos_pairs(stats, pos1, pos2)
                
                if word_mi_values:
                    print(f"\n'{pos1}' -> '{pos2}' 词对互信息 (前10个):")
                    print("排名  词对              互信息值")
                    print("-" * 35)
                    for i, ((word1, word2), mi_val) in enumerate(word_mi_values[:10], 1):
                        print(f"{i:2d}    {word1} -> {word2:12s}  {mi_val:8.4f}")
                else:
                    print(f"未找到 '{pos1}' -> '{pos2}' 词性之间的词对。")
            else:
                print(f"词性 '{pos1}' 或 '{pos2}' 不存在于语料库中。")
                
        except KeyboardInterrupt:
            print("\n程序被用户中断。")
            break
        except Exception as e:
            print(f"发生错误: {e}")

if __name__ == "__main__":
    main()