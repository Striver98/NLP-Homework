import re
import math
from collections import Counter

def extract_chinese_characters(text):
    """
    从文本中提取所有汉字字符
    :param text: 输入文本
    :return: 汉字字符列表
    """
    # 使用正则表达式匹配汉字字符（Unicode范围：\u4e00-\u9fff）
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    return chinese_chars

def calculate_character_probabilities(characters):
    """
    计算单个汉字出现的概率
    :param characters: 汉字字符列表
    :return: 字典，键为汉字，值为概率
    """
    total_chars = len(characters)
    char_counts = Counter(characters)
    
    # 计算每个汉字的概率
    char_probs = {char: count / total_chars for char, count in char_counts.items()}
    return char_probs, char_counts, total_chars

def calculate_bigram_probabilities(characters):
    """
    计算邻近汉字对的概率
    :param characters: 汉字字符列表
    :return: 字典，键为汉字对元组，值为概率
    """
    # 创建邻近汉字对
    bigrams = [(characters[i], characters[i+1]) for i in range(len(characters) - 1)]
    total_bigrams = len(bigrams)
    bigram_counts = Counter(bigrams)
    
    # 计算每个汉字对的概率
    bigram_probs = {bigram: count / total_bigrams for bigram, count in bigram_counts.items()}
    return bigram_probs, bigram_counts, total_bigrams

def calculate_pmi(char_probs, bigram_probs, char_counts, total_chars):
    """
    计算点式互信息(PMI)
    :param char_probs: 单个汉字概率字典
    :param bigram_probs: 汉字对概率字典
    :param char_counts: 汉字计数字典
    :param total_chars: 总汉字数
    :return: PMI字典，键为汉字对元组，值为PMI值
    """
    pmi_values = {}
    
    for bigram, bigram_prob in bigram_probs.items():
        char1, char2 = bigram
        if char1 in char_probs and char2 in char_probs:
            char1_prob = char_probs[char1]
            char2_prob = char_probs[char2]
            
            # 计算PMI: log(P(x,y) / (P(x) * P(y)))
            if char1_prob > 0 and char2_prob > 0:
                pmi = math.log2(bigram_prob / (char1_prob * char2_prob))
                pmi_values[bigram] = pmi
    
    return pmi_values

def analyze_character_relationships(text, top_n=20):
    """
    分析汉字之间的关系，包括概率和PMI
    :param text: 输入文本
    :param top_n: 返回最常见的N个汉字对
    :return: 分析结果
    """
    # 提取汉字
    characters = extract_chinese_characters(text)
    
    # 计算单个汉字概率
    char_probs, char_counts, total_chars = calculate_character_probabilities(characters)
    
    # 计算汉字对概率
    bigram_probs, bigram_counts, total_bigrams = calculate_bigram_probabilities(characters)
    
    # 计算PMI
    pmi_values = calculate_pmi(char_probs, bigram_probs, char_counts, total_chars)
    
    # 获取最常见的汉字对
    common_bigrams = bigram_counts.most_common(top_n)
    
    # 获取PMI值最高的汉字对
    sorted_pmi = sorted(pmi_values.items(), key=lambda x: x[1], reverse=True)[:top_n]
    
    return {
        'characters': characters,
        'char_probs': char_probs,
        'char_counts': char_counts,
        'total_chars': total_chars,
        'bigram_probs': bigram_probs,
        'bigram_counts': bigram_counts,
        'total_bigrams': total_bigrams,
        'pmi_values': pmi_values,
        'common_bigrams': common_bigrams,
        'sorted_pmi': sorted_pmi
    }

def load_corpus(file_path):
    """
    从文件加载语料库
    :param file_path: 文件路径
    :return: 文件内容
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

def calculate_user_bigram_pmi(char1, char2, char_probs, bigram_probs):
    """
    计算用户输入的两个汉字之间的PMI值和邻近同现概率
    :param char1: 第一个汉字
    :param char2: 第二个汉字
    :param char_probs: 单个汉字概率字典
    :param bigram_probs: 汉字对概率字典
    :return: PMI值和邻近同现概率
    """
    # 检查汉字是否在语料库中
    if char1 not in char_probs:
        return None, None, f"汉字 '{char1}' 不在语料库中"
    
    if char2 not in char_probs:
        return None, None, f"汉字 '{char2}' 不在语料库中"
    
    # 创建汉字对
    bigram = (char1, char2)
    
    # 获取邻近同现概率
    bigram_prob = bigram_probs.get(bigram, 0)
    
    # 计算PMI值
    char1_prob = char_probs[char1]
    char2_prob = char_probs[char2]
    
    if char1_prob > 0 and char2_prob > 0:
        if bigram_prob > 0:
            pmi = math.log2(bigram_prob / (char1_prob * char2_prob))
        else:
            pmi = float('-inf')  # 如果汉字对概率为0，则PMI为负无穷
    else:
        return None, None, "汉字概率计算错误"
    
    return pmi, bigram_prob, None

# 主程序入口
if __name__ == "__main__":
    # 加载语料库
    corpus_path = "corpus/ChineseCorpus2025_cleaned.txt"
    corpus_text = load_corpus(corpus_path)
    
    # 分析汉字关系
    results = analyze_character_relationships(corpus_text)
    
    # 输出结果
    print("=== 汉字点式互信息(PMI)分析结果 ===")
    print(f"总汉字数: {results['total_chars']}")
    print(f"总汉字对数: {results['total_bigrams']}")
    print()
    
    print("最常见的20个汉字:")
    sorted_chars = sorted(results['char_counts'].items(), key=lambda x: x[1], reverse=True)
    for char, count in sorted_chars[:20]:
        prob = results['char_probs'][char]
        print(f"  {char}: {count} 次 (概率: {prob:.6f})")
    print()
    
    print("最常见的20个邻近汉字对:")
    for bigram, count in results['common_bigrams']:
        prob = results['bigram_probs'][bigram]
        char1, char2 = bigram
        pmi = results['pmi_values'].get(bigram, 0)
        print(f"  {char1}{char2}: {count} 次 (概率: {prob:.6f}, PMI: {pmi:.4f})")
    print()
    
    print("PMI值最高的20个汉字对:")
    for bigram, pmi in results['sorted_pmi']:
        prob = results['bigram_probs'][bigram]
        char1, char2 = bigram
        print(f"  {char1}{char2}: PMI = {pmi:.4f} (概率: {prob:.6f})")
    
    print("\n" + "="*50)
    print("用户自定义汉字对PMI计算功能")
    print("="*50)
    
    # 用户交互部分
    while True:
        try:
            print("\n请输入两个汉字（输入'quit'退出）:")
            user_input = input("请输入: ").strip()
            
            if user_input.lower() == 'quit':
                print("程序结束。")
                break
            
            # 检查输入长度
            if len(user_input) != 2:
                print("请输入恰好两个汉字。")
                continue
            
            char1, char2 = user_input[0], user_input[1]
            
            # 检查是否为汉字
            if not re.match(r'^[\u4e00-\u9fff]$', char1):
                print(f"'{char1}' 不是汉字。")
                continue
                
            if not re.match(r'^[\u4e00-\u9fff]$', char2):
                print(f"'{char2}' 不是汉字。")
                continue
            
            # 计算PMI和邻近同现概率
            pmi, prob, error = calculate_user_bigram_pmi(
                char1, char2, 
                results['char_probs'], 
                results['bigram_probs']
            )
            
            if error:
                print(f"计算错误: {error}")
            else:
                print(f"\n汉字对 '{char1}{char2}' 的分析结果:")
                print(f"  邻近同现概率: {prob:.6f}")
                if pmi == float('-inf'):
                    print(f"  点式互信息(PMI): -∞ (汉字对未在语料库中出现)")
                else:
                    print(f"  点式互信息(PMI): {pmi:.4f}")
                    
        except KeyboardInterrupt:
            print("\n程序被用户中断。")
            break
        except Exception as e:
            print(f"发生错误: {e}")