# 1. 安装必要的库
# pip install pymupdf python-docx tqdm

import fitz  # PyMuPDF
import docx
import json
import re

# 2. PDF解析函数
def parse_pdf(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"  # 提取纯文本
    doc.close()
    return text

# 3. DOCX解析函数
def parse_docx(file_path):
    doc = docx.Document(file_path)
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text

# 4. 解析文档
prd_text = parse_pdf("智能家居中枢产品需求V1.2.pdf")
print(prd_text[:500])  # 查看前500个字符