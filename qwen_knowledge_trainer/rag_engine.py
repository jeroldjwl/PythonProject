import os
import logging
from typing import List, Dict, Optional
from pathlib import Path
import shutil

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .config import RAG_CONFIG, MODEL_CACHE_DIR
from .document_parser import DocumentParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGEngine:
    """RAG 引擎：处理文档向量化与检索"""
    
    def __init__(self):
        self.embedding_model_name = RAG_CONFIG["embedding_model"]
        self.vector_db_path = RAG_CONFIG["vector_db_path"]
        self.top_k = RAG_CONFIG["top_k"]
        
        # 初始化 Embedding 模型
        logger.info(f"正在加载 Embedding 模型: {self.embedding_model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            cache_folder=str(MODEL_CACHE_DIR),
            model_kwargs={'device': 'cpu'} # 为了节省显存给 vLLM，Embedding 跑在 CPU 上
        )
        self.vector_db = None
        self._load_vector_db()

    def _load_vector_db(self):
        """加载现有的向量库"""
        if os.path.exists(self.vector_db_path):
            try:
                self.vector_db = FAISS.load_local(
                    str(self.vector_db_path), 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                logger.info("成功加载本地向量库")
            except Exception as e:
                logger.error(f"加载向量库失败: {e}")
                self.vector_db = None

    def process_and_add_file(self, file_path: str):
        """解析单个文件并加入向量库"""
        logger.info(f"正在处理文件并加入 RAG: {file_path}")
        
        # 1. 解析文件
        parser = DocumentParser()
        text = parser.parse_document(Path(file_path))  # 使用 parse_document 而不是 parse_file
        if not text:
            logger.warning(f"文件内容为空或解析失败: {file_path}")
            return False
            
        # 2. 切分文本
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAG_CONFIG["chunk_size"],
            chunk_overlap=RAG_CONFIG["chunk_overlap"]
        )
        chunks = text_splitter.split_text(text)
        
        # 3. 转换为 LangChain 文档格式
        docs = [Document(page_content=c, metadata={"source": os.path.basename(file_path)}) for c in chunks]
        
        # 4. 更新向量库
        if self.vector_db is None:
            self.vector_db = FAISS.from_documents(docs, self.embeddings)
        else:
            self.vector_db.add_documents(docs)
            
        # 5. 持久化保存
        self.vector_db.save_local(str(self.vector_db_path))
        logger.info(f"文件 {file_path} 已成功向量化并保存")
        return True

    def query(self, query_text: str) -> str:
        """检索相关上下文，优化为更精简的格式以减少 token 占用"""
        if self.vector_db is None:
            return ""
            
        docs = self.vector_db.similarity_search(query_text, k=self.top_k)
        
        # 优化格式：去除冗余描述，只保留核心内容
        context_parts = []
        for i, d in enumerate(docs, 1):
            # 提取核心内容（限制单个片段长度，避免过长）
            content = d.page_content[:400] if len(d.page_content) > 400 else d.page_content
            source = d.metadata.get('source', '未知来源')
            context_parts.append(f"[片段{i}|来源:{source}]\n{content}")
        
        context = "\n\n".join(context_parts)
        return context

    def clear_db(self):
        """清空向量库"""
        if os.path.exists(self.vector_db_path):
            shutil.rmtree(self.vector_db_path)
        self.vector_db = None
        logger.info("向量库已清空")
