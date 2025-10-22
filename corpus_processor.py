import os
import chardet
import re

def detect_encoding(file_path):
    """检测文件编码，返回编码名称和置信度。"""
    with open(file_path, 'rb') as f:
        # 读取文件头部一部分数据进行检测即可，无需读取整个文件，提高效率
        raw_data = f.read(32 * 1024)
        result = chardet.detect(raw_data)
        return result['encoding'], result['confidence']

def clean_text(text):
    """清洗文本，移除乱码和特殊字符。"""
    # 移除常见的乱码字符
    cleaned = text.replace('\x00', '')  # 移除空字节
    cleaned = cleaned.replace('\ufffd', '')  # 移除替换字符
    # 移除特殊符号，如■等
    cleaned = re.sub(r'[■□▲△○●◆◇■□★☆◆◇]', '', cleaned)
    # 移除其他可能的特殊符号
    cleaned = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', cleaned)
    # 使用正则表达式将所有连续的空白字符（包括换行、制表符）替换为单个空格
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()

def extract_articles_v3(lines):
    """从行列表中提取文章 - 更准确的版本"""
    articles = []
    
    # 将所有行合并为一个字符串，便于处理跨行内容
    full_text = ''.join(lines)
    
    # 匹配文章的正则表达式
    # 格式: 标题\t"内容"\t日期\t(可选的)来源
    # 使用 re.DOTALL 也可以处理内容中的换行符，但当前模式已能处理
    article_pattern = r'([^\t]+)\t"((?:[^"]|\\")*)"\t([^\t]+)(?:\t([^\t\n]+))?'
    
    # re.finditer 在处理大型文本时比 re.findall 更节省内存
    matches = re.finditer(article_pattern, full_text)
    
    for match in matches:
        title = match.group(1).strip()
        content = match.group(2) # 不在这里strip，交给clean_text统一处理
        date = match.group(3).strip()
        source = match.group(4).strip() if match.group(4) else ""
        
        # 清洗内容
        cleaned_content = clean_text(content)
        
        if title and cleaned_content:  # 确保标题和内容都不为空
            articles.append({
                'title': title,
                'date': date,
                'source': source,
                'content': cleaned_content
            })
    
    # 如果正则表达式没有找到文章，可以打印一个警告
    if not articles and full_text.strip():
        print("警告: 未能通过正则表达式提取到任何文章。请检查语料库格式。")
        # 这里移除了原有的后备提取方法，因为它复杂且效果不如正则
    
    return articles

def process_corpus(input_file, output_file):
    """处理语料库文件"""
    # 检测文件编码，一次性获取编码和置信度
    encoding, confidence = detect_encoding(input_file)
    print(f"检测到文件编码: {encoding} (置信度: {confidence:.2f})")
    
    # 读取文件
    with open(input_file, 'r', encoding=encoding, errors='ignore') as f:
        lines = f.readlines()
    
    print(f"读取到 {len(lines)} 行文本")
    
    # 提取文章（只使用最可靠的v3版本）
    articles = extract_articles_v3(lines)
    print(f"提取到 {len(articles)} 篇文章")
    
    # 保存处理后的文章
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, article in enumerate(articles):
            f.write(f"标题: {article['title']}\n")
            f.write(f"日期: {article['date']}\n")
            f.write(f"来源: {article['source']}\n")
            f.write(f"内容: {article['content']}\n")
            f.write("\n")  # 文章之间用空行分隔
            
            # 显示前几篇文章作为示例
            if i < 3:
                print(f"\n--- 第{i+1}篇文章示例 ---")
                print(f"标题: {article['title']}")
                print(f"日期: {article['date']}")
                print(f"来源: {article['source']}")
                print(f"内容预览: {article['content'][:100]}...")
    
    print(f"\n处理完成，结果保存至 {output_file}")

if __name__ == "__main__":
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 设置输入和输出文件路径
    input_file = os.path.join(script_dir, "corpus", "ChineseCorpus202501.txt")
    output_file = os.path.join(script_dir, "corpus", "ChineseCorpus202501_cleaned.txt")
    
    # 处理语料库
    process_corpus(input_file, output_file)