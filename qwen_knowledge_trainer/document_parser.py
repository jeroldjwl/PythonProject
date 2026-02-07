"""
文档解析模块
支持解析 PDF、DOC、DOCX、TXT、Markdown 等格式的文档
"""
import logging
import traceback
from pathlib import Path
from typing import List, Dict
import re

# 导入文档解析库
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None
    
try:
    import docx
except ImportError:
    docx = None

from .config import DATA_CONFIG, PARSED_DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentParser:
    """文档解析器，支持多种格式"""
    
    def __init__(self):
        self.supported_formats = DATA_CONFIG["supported_formats"]
        self.encoding = DATA_CONFIG["encoding"]
        
    def parse_pdf(self, file_path: Path) -> str:
        """解析 PDF 文件"""
        if fitz is None:
            raise ImportError("请安装 PyMuPDF: pip install pymupdf")
        
        try:
            doc = fitz.open(file_path)
            text = ""
            for page_num, page in enumerate(doc, 1):
                page_text = page.get_text("text")
                text += f"\n\n=== 第 {page_num} 页 ===\n\n{page_text}"
            
            logger.info(f"成功解析 PDF: {file_path.name}, 共 {len(doc)} 页")
            return text
        except Exception as e:
            logger.error(f"解析 PDF 失败 {file_path}: {e}")
            logger.error(traceback.format_exc())
            return ""
        finally:
            # 确保文档被正确关闭
            if doc and not doc.is_closed:
                doc.close()
    
    def parse_docx(self, file_path: Path) -> str:
        """解析 DOCX 文件"""
        if docx is None:
            raise ImportError("请安装 python-docx: pip install python-docx")
        
        try:
            doc = docx.Document(file_path)
            text = "\n\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            logger.info(f"成功解析 DOCX: {file_path.name}, 共 {len(doc.paragraphs)} 段")
            return text
        except Exception as e:
            logger.error(f"解析 DOCX 失败 {file_path}: {e}")
            return ""
    
    def parse_txt(self, file_path: Path) -> str:
        """解析纯文本文件"""
        try:
            with open(file_path, 'r', encoding=self.encoding, errors='ignore') as f:
                text = f.read()
            logger.info(f"成功解析 TXT: {file_path.name}")
            return text
        except Exception as e:
            logger.error(f"解析 TXT 失败 {file_path}: {e}")
            return ""
    
    def parse_markdown(self, file_path: Path) -> str:
        """解析 Markdown 文件"""
        return self.parse_txt(file_path)
    
    def clean_text(self, text: str) -> str:
        """清洗文本"""
        # 去除多余的空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        # 去除特殊控制字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        # 去除首尾空白
        text = text.strip()
        return text
    
    def parse_document(self, file_path: Path) -> str:
        """根据文件扩展名自动选择解析方法"""
        suffix = file_path.suffix.lower()
        
        if suffix not in self.supported_formats:
            logger.warning(f"不支持的文件格式: {suffix}, 文件: {file_path.name}")
            return ""
        
        # 根据文件类型调用相应的解析方法
        parser_map = {
            '.pdf': self.parse_pdf,
            '.docx': self.parse_docx,
            '.txt': self.parse_txt,
            '.md': self.parse_markdown,
        }
        
        parser_func = parser_map.get(suffix)
        if parser_func:
            text = parser_func(file_path)
            return self.clean_text(text)
        
        return ""
    
    def parse_directory(self, directory: Path) -> Dict[str, str]:
        """解析整个目录中的所有文档"""
        if not directory.exists():
            logger.error(f"目录不存在: {directory}")
            return {}
        
        results = {}
        files = [f for f in directory.rglob("*") if f.is_file() and f.suffix.lower() in self.supported_formats]
        
        logger.info(f"发现 {len(files)} 个支持的文档文件")
        
        for file_path in files:
            logger.info(f"正在解析: {file_path.name}")
            text = self.parse_document(file_path)
            
            if text:
                # 使用相对路径作为键
                relative_path = str(file_path.relative_to(directory))
                results[relative_path] = text
                
                # 保存解析后的文本
                output_file = PARSED_DATA_DIR / f"{file_path.stem}_parsed.txt"
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(text)
                logger.info(f"已保存解析结果到: {output_file.name}")
        
        logger.info(f"成功解析 {len(results)} 个文档")
        return results


def main():
    """测试文档解析功能"""
    from .config import KNOWLEDGE_BASE_DIR
    
    parser = DocumentParser()
    results = parser.parse_directory(KNOWLEDGE_BASE_DIR)
    
    print(f"\n解析完成，共 {len(results)} 个文档")
    for file_name, text in results.items():
        print(f"\n文件: {file_name}")
        print(f"内容长度: {len(text)} 字符")
        print(f"预览: {text[:200]}...")


if __name__ == "__main__":
    main()
