#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
对已处理的中文语料进行词性标注
使用jieba分词工具进行分词和词性标注
"""

import jieba
import jieba.posseg as pseg
import re
import os

def load_corpus(file_path):
    """
    加载语料文件
    :param file_path: 语料文件路径
    :return: 语料内容
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

def extract_content_text(corpus_text):
    """
    从语料中提取纯文本内容（去除标题、日期、来源等元数据）
    :param corpus_text: 原始语料文本
    :return: 纯文本内容列表
    """
    # 按文章分割
    articles = corpus_text.split('\n\n')
    content_texts = []
    
    for article in articles:
        lines = article.strip().split('\n')
        content_line = None
        
        # 查找内容行
        for line in lines:
            if line.startswith('内容:'):
                content_line = line[3:].strip()  # 去掉"内容:"前缀
                break
        
        if content_line:
            # 清理内容行，去除括号内的记者信息
            cleaned_content = re.sub(r'（记者.*?）', '', content_line)
            cleaned_content = re.sub(r'\(记者.*?\)', '', cleaned_content)
            content_texts.append(cleaned_content)
    
    return content_texts

def pos_tag_text(text):
    """
    对文本进行词性标注
    :param text: 输入文本
    :return: 标注后的词语和词性列表
    """
    # 使用jieba进行词性标注
    words = pseg.cut(text)
    tagged_words = []
    
    for word, flag in words:
        # 过滤掉空字符串和纯标点符号
        if word.strip() and not re.match(r'^[^\u4e00-\u9fffA-Za-z0-9]+$', word):
            tagged_words.append((word, flag))
    
    return tagged_words

def pos_tag_corpus(input_file, output_file):
    """
    对整个语料库进行词性标注，输出格式只包含文章内容
    :param input_file: 输入语料文件路径
    :param output_file: 输出标注后语料文件路径
    """
    print("正在加载语料...")
    corpus_text = load_corpus(input_file)
    
    print("正在提取文本内容...")
    content_texts = extract_content_text(corpus_text)
    
    print(f"共提取到 {len(content_texts)} 篇文章内容")
    
    print("正在进行词性标注...")
    total_words = 0
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # 对每篇文章进行处理，只输出文章内容，不包含文档ID
        for i, text in enumerate(content_texts):
            if text.strip():  # 确保文本不为空
                # 进行词性标注
                tagged_words = pos_tag_text(text)
                total_words += len(tagged_words)
                
                # 写入标注结果，只包含词语/词性，不包含文档ID
                for word, pos in tagged_words:
                    f.write(f"{word}/{pos} ")
                f.write("\n")
            
            # 每处理100篇文章显示一次进度
            if (i + 1) % 100 == 0:
                print(f"已处理 {i+1} 篇文章，标注词汇数: {total_words}")
    
    print(f"词性标注完成！")
    print(f"总文章数: {len(content_texts)}")
    print(f"总标注词汇数: {total_words}")
    print(f"结果已保存至: {output_file}")

def main():
    """
    主函数
    """
    # 输入输出文件路径
    input_file = "corpus/ChineseCorpus202501_cleaned.txt"
    output_file = "corpus/ChineseCorpus202501_pos_tagged.txt"
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 输入文件 {input_file} 不存在")
        return
    
    # 进行词性标注
    pos_tag_corpus(input_file, output_file)

if __name__ == "__main__":
    main()