import textwrap
import re

# 只清理一行，不识别表格
def split_pdf_lines(text):
    lines = text.splitlines()

    result = []

    for line in lines:
        result.append(line.strip())

    return result

def merge_label_value_lines(lines):
    result = []
    i = 0

    while i < len(lines):
        j = i + 1

        while j < len(lines) and lines[j].strip() == '':
            j += 1

        if j < len(lines) and re.fullmatch(r'[\d,.+\-%]+', lines[j]):
            tmp = f'{lines[i]}：{lines[j]}'
            result.append(tmp)
            i = j + 1
        else:
            result.append(lines[i])
            i += 1

    return result

# pdf清洗
def clean_pdf_text(text):
    text = textwrap.dedent(text).strip()

    text = re.sub(r'(?m)^[ \t]+', '', text)
    text = re.sub(r'(?m)[ \t]+$', '', text)

    text = re.sub(r'\n{2,}', '<PARAGRAPH>', text)
    text = re.sub(r'\n', '', text)
    text = text.replace('<PARAGRAPH>', '\n\n')

    return text

# 表格判断
def detect_table_regions(lines):
    regions = []
    i = 0

    while i < len(lines):
        start = i
        pair_count = 0

        while i < len(lines):
            if not lines[i].strip():
                break

            j = i + 1

            while j < len(lines) and not lines[j].strip():
                j += 1

            if j < len(lines) and re.fullmatch(r'[\d,.+\-%]+', lines[j]):
                pair_count += 1
                i = j + 1
            else:
                break

        if pair_count >= 2:
            if start > 0 and lines[start - 1].strip():
                start -= 1

            regions.append({
                "start": start,
                "end": i
            })
        else:
            i = start + 1

    return regions

def clean_text_with_tables(text):
    lines = split_pdf_lines(text)
    regions = detect_table_regions(lines)

    result = []
    current = 0

    for region in regions:
        # 清洗表格之前的普通文本
        normal_text = '\n'.join(lines[current:region["start"]])
        if normal_text.strip():
            result.append(clean_pdf_text(normal_text))

        # 处理表格区域
        table_lines = lines[region["start"]:region["end"]]
        table_lines = merge_label_value_lines(table_lines)
        result.append('\n'.join(table_lines))

        current = region["end"]

    # 处理最后一段普通文本
    normal_text = '\n'.join(lines[current:])
    if normal_text.strip():
        result.append(clean_pdf_text(normal_text))

    return '\n\n'.join(result)

# 基于固定长度进行文本切分
def text_chunking(text, chunk_size = 150, overlap = 30):
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    text = textwrap.dedent(text).strip()
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return chunks

def get_overlap_sentences(sentences, overlap = 20):
    if overlap == 0:
        return []
    overlap_sentences = []
    current_chunk = ""
    for i in sentences[::-1]:
        overlap_sentences.append(i)
        current_chunk = i + current_chunk
        if len(current_chunk) >= overlap:
            break
    return overlap_sentences[::-1]

# 基于句子进行chunk
def chunk_text_by_sentences(text, chunk_size=30, overlap=5):
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    if not text.strip():
        return []

    text = clean_text_with_tables(text)
    
    sentences = re.split(r'(?<=[。！？])', text)  # 按中文句号、问号、感叹号分割
    sentences = [s.strip() for s in sentences if s.strip()]  # 去除空白句子
    chunks = []
    current_chunk = []

    for sentence in sentences:
        # 对于超长句子进行二次切分，使用固定长度进行切分
        if len(sentence) > chunk_size:
            # 先保存之前积累的普通文本
            if chunk_size <= overlap:
                raise ValueError("chunk_size must be greater than overlap for long sentences.")
            if current_chunk:
                chunks.append("".join(current_chunk))
            long_chunks = []
            step = chunk_size - overlap
            for i in range(0, len(sentence), step):
                chunk = sentence[i:i + chunk_size]
                if not chunk:
                    break
                long_chunks.append(chunk)
                if i + chunk_size >= len(sentence):
                    break
            # 保存所有切片
            chunks.extend(long_chunks)
            # 清空当前状态
            current_chunk = []
            continue
        # 对于正常长度的句子处理，直接利用句子边界进行处理
        current_text = ''.join(current_chunk)
        if len(current_text) + len(sentence) <= chunk_size:
            current_chunk.append(sentence)
        else:
            if current_chunk:
                chunks.append(current_text)
                overlap_sentences = get_overlap_sentences(current_chunk, overlap)
                current_chunk = overlap_sentences
            current_chunk.append(sentence)
    # 保留最后一个chunk
    if current_chunk:
        chunks.append(''.join(current_chunk))

    return chunks

# pdf每页切片
def chunk_pdf_pages(pages, chunk_size = 150, overlap = 30):
    result = []

    for item in pages:
        page = item['page']
        text = item['text']
        chunks = chunk_text_by_sentences(
            text,
            chunk_size = chunk_size,
            overlap = overlap
        )

        for chunk in chunks:
            result.append({
                'page': page,
                'text':chunk
            })

    return result

if __name__ == "__main__":
    text = """公司持续推进研发创新
    研发投入情况表
    本期费用化研发投入
    10,733,830,471.53
    本期资本化研发投入
    554,613,800.38
    公司持续优化业务结构。"""

    print(clean_text_with_tables(text))