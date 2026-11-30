from src.chunking import chunk_text_by_sentences,text_chunking,chunk_pdf_pages,clean_pdf_text,split_pdf_lines,merge_label_value_lines,detect_table_regions,clean_text_with_tables
import pytest   # pytest的使用需要将函数名设置为test_*的格式

# 1.固定长度切分测试
def test_text_chunking():
    text = "A" * 250

    chunks = text_chunking(
        text,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) == 3 # assert则检查结果是否和预期一致，本句用于判断生成的chunk数
    assert len(chunks[0]) == 100
    assert len(chunks[1]) == 100
    assert len(chunks[2]) == 90

# 2.异常输入测试，固定长度切分
def test_text_chunking_invalid_chunk_size():
    with pytest.raises(ValueError): # pytest.raises(): 用于检查异常是否按照预期发生
        text_chunking("Hello World", chunk_size=0)  # 测试当chunk大小为0时的异常抛出


def test_text_chunking_invalid_overlap():
    with pytest.raises(ValueError):
        text_chunking("Hello World", chunk_size=100, overlap=100)   # 测试overlap超过chunk大小时的异常抛出

def test_chunk_text_by_sentences():
    text = "公司成立于2000年。公司总部位于上海。公司主营软件开发。"

    chunks = chunk_text_by_sentences(
        text,
        chunk_size=30,
        overlap=5
    )

    assert len(chunks) > 0  # 判断切分的生成
    assert all(isinstance(chunk, str) for chunk in chunks)  # 判断每个chunk都是字符串
    assert "".join(chunks).strip() != ""    # 判断不是空内容

# 3.测试单个句子长度超过 chunk_size 时，函数能否正确处理
def test_chunk_text_by_sentences_long_sentence():
    text = "A" * 80

    chunks = chunk_text_by_sentences(
        text,
        chunk_size=30,
        overlap=5
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 30 for chunk in chunks)
    assert "".join(chunks).startswith("A" * 30)

# 页面切分测试
def test_chunk_pdf_pages():
    pages = [
        {'page': 1, 'text': '第一页内容。'},
        {'page': 2, 'text': '第二页内容。'}
    ]

    chunks = chunk_pdf_pages(
        pages,
        chunk_size=150,
        overlap=30
    )

    assert len(chunks) == 2
    assert chunks[0]['page'] == 1
    assert chunks[1]['page'] == 2
    assert all('page' in chunk and 'text' in chunk for chunk in chunks)
    assert all(chunk['text'].strip() != '' for chunk in chunks)

# 单页多chunk测试
def test_chunk_pdf_pages_multiple_chunks():
    pages = [
        {'page': 5, 'text': '公司成立于2000年。' * 20}
    ]

    chunks = chunk_pdf_pages(
        pages,
        chunk_size=30,
        overlap=5
    )

    assert len(chunks) > 1
    assert all(chunk['page'] == 5 for chunk in chunks)
    assert all(isinstance(chunk['text'], str) for chunk in chunks)

# 空白页测试
def test_chunk_pdf_pages_empty_page():
    pages = [
        {'page': 1, 'text': '公司成立于2000年。'},
        {'page': 2, 'text': ''},
        {'page': 3, 'text': '公司总部位于上海。'}
    ]

    chunks = chunk_pdf_pages(pages)

    assert all(chunk['text'].strip() != '' for chunk in chunks)
    assert all(chunk['page'] != 2 for chunk in chunks)
    assert {chunk['page'] for chunk in chunks} == {1, 3}

def test_chunk_text_with_pdf_newlines():
    text = """海尔智家总部位于山东省青岛市崂山
    区海尔科创生态园。

    公司主要从事家电的研发、生产及销售。"""

    result = chunk_text_by_sentences(
        text,
        chunk_size=100,
        overlap=10
    )

    assert len(result) > 0
    assert any("崂山区海尔科创生态园" in chunk for chunk in result)
    assert any("公司主要从事家电" in chunk for chunk in result)

# clean_pdf_text测试
def test_clean_single_newline():
    text = "海尔智家总部位于青岛\n崂山区海尔科创生态园。"

    result = clean_pdf_text(text)

    assert result == "海尔智家总部位于青岛崂山区海尔科创生态园。"

def test_clean_multiple_newlines():
    text = "第一段内容。\n\n\n\n第二段内容。"

    result = clean_pdf_text(text)

    assert result == "第一段内容。\n\n第二段内容。"

def test_clean_indentation():
    text = "第一段内容。    \n    第二段内容。   "

    result = clean_pdf_text(text)

    assert result == "第一段内容。第二段内容。"

# 单句清理测试
def test_split_pdf_lines():
    text = "研发投入情况表\n本期费用化研发投入\n10,733,830,471.53\n\n研发人员数量\n22,925"

    result = split_pdf_lines(text)

    assert result == [
        "研发投入情况表",
        "本期费用化研发投入",
        "10,733,830,471.53",
        "",
        "研发人员数量",
        "22,925"
    ]

def test_merge_label_value_lines():
    lines = [
        "研发投入情况表",
        "本期费用化研发投入",
        "10,733,830,471.53",
        "研发投入总额占营业收入比例（%）",
        "3.95",
        "",
        "研发人员的数量",
        "22,925"
    ]

    result = merge_label_value_lines(lines)

    assert result == [
        "研发投入情况表",
        "本期费用化研发投入：10,733,830,471.53",
        "研发投入总额占营业收入比例（%）：3.95",
        "",
        "研发人员的数量：22,925"
    ]

# 验证表格合并后数值不会被拆散
def test_merge_label_value_lines_preserves_amount():
    lines = [
        "本期费用化研发投入",
        "10,733,830,471.53",
        "研发投入合计",
        "11,288,444,271.91"
    ]

    result = merge_label_value_lines(lines)

    assert "本期费用化研发投入：10,733,830,471.53" in result
    assert "研发投入合计：11,288,444,271.91" in result

# 表格判断测试
def test_detect_table_regions():
    lines = [
        "研发投入情况表",
        "本期费用化研发投入",
        "10,733,830,471.53",
        "本期资本化研发投入",
        "554,613,800.38",
        "研发投入合计",
        "11,288,444,271.91",
        "公司持续推进技术创新"
    ]

    result = detect_table_regions(lines)

    assert result == [
        {
            "start": 0,
            "end": 7
        }
    ]

def test_detect_table_regions_with_pdf():
    from src.document_load import load_pdf

    pages = load_pdf("data/raw/haier_2024_annual_report.pdf")

    lines = split_pdf_lines(pages[43]["text"])
    regions = detect_table_regions(lines)

    print("识别到的表格区域：", regions)

    for region in regions:
        print("\n表格内容：")
        for line in lines[region["start"]:region["end"]]:
            print(line)

    assert len(regions) > 0

# 文本和表格混合测试
def test_clean_text_with_tables():
    text = """公司持续推进研发创新
    研发投入情况表
    本期费用化研发投入
    10,733,830,471.53
    本期资本化研发投入
    554,613,800.38
    公司持续优化业务结构。"""

    result = clean_text_with_tables(text)

    assert "公司持续推进研发创新" in result
    assert "研发投入情况表" in result
    assert "本期费用化研发投入：10,733,830,471.53" in result
    assert "本期资本化研发投入：554,613,800.38" in result
    assert "公司持续优化业务结构" in result

# 只有一组字段与数值不视为表格
def test_single_pair_not_detected_as_table():
    lines = [
        "研发投入",
        "10,733,830,471.53",
        "公司持续推进创新"
    ]

    assert detect_table_regions(lines) == []