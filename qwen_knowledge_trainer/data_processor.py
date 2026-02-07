"""
数据预处理模块
将解析后的文档转换为适合继续预训练的格式
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import re

from .config import DATA_CONFIG, TRAINING_DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """数据处理器，将文档转换为训练格式"""
    
    def __init__(self):
        self.chunk_size = DATA_CONFIG["chunk_size"]
        self.chunk_overlap = DATA_CONFIG["chunk_overlap"]
        
    def split_text_by_chunks(self, text: str, metadata: str = "") -> List[str]:
        """
        将长文本切分成多个块
        
        Args:
            text: 待切分的文本
            metadata: 文档的元数据（如文件名）
            
        Returns:
            切分后的文本块列表
        """
        chunks = []
        text_length = len(text)
        
        if text_length <= self.chunk_size:
            return [text]
        
        start = 0
        while start < text_length:
            end = start + self.chunk_size
            
            # 如果不是最后一块，尝试在句子边界处切分
            if end < text_length:
                # 寻找最近的句子结束符
                sentence_ends = [text.rfind(sep, start, end) for sep in ['。', '！', '？', '\n\n', '. ', '! ', '? ']]
                best_end = max([e for e in sentence_ends if e > start], default=end)
                
                if best_end > start:
                    end = best_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # 下一块的起始位置，包含重叠部分
            start = end - self.chunk_overlap if end < text_length else text_length
        
        logger.info(f"文本切分完成: 原始长度 {text_length}, 切分为 {len(chunks)} 块")
        return chunks
    
    def create_pretrain_samples(self, documents: Dict[str, str]) -> List[Dict]:
        """
        为继续预训练创建样本
        格式：纯文本形式，模型将学习文档的语言模式和知识
        
        Args:
            documents: {文件名: 文本内容} 的字典
            
        Returns:
            训练样本列表
        """
        samples = []
        
        for file_name, text in documents.items():
            # 切分文档
            chunks = self.split_text_by_chunks(text, file_name)
            
            for idx, chunk in enumerate(chunks):
                # 继续预训练格式：直接使用文本
                sample = {
                    "text": chunk,
                    "source": file_name,
                    "chunk_id": idx
                }
                samples.append(sample)
        
        logger.info(f"创建了 {len(samples)} 个预训练样本")
        return samples
    
    def create_qa_samples(self, documents: Dict[str, str]) -> List[Dict]:
        """
        创建问答格式的样本
        核心策略：混合训练 - 同时学会“总结”和“详述”两种模式
        """
        samples = []
            
        for file_name, text in documents.items():
            doc_title = Path(file_name).stem
            chunks = self.split_text_by_chunks(text, file_name)
                
            for idx, chunk in enumerate(chunks):
                # 提取第一句话作为总结的基础
                sentences = chunk.split('。')
                first_sentence = sentences[0] if len(sentences) > 0 else chunk[:50]
                # 提取关键词（取前3句）
                summary_part = '。'.join(sentences[:3]) + '。' if len(sentences) >= 3 else chunk[:150]
                    
                # ==== 类型 1：总结/概括类指令 ====
                # 教模型：当用户说“总结”“概括”时，只给关键信息
                samples.append({
                    "instruction": f"请简要概括文档《{doc_title}》中这部分的核心内容。",
                    "input": f"文档原文：\n{chunk}",
                    "output": f"根据《{doc_title}》的记载，这部分主要讲述了：{summary_part} 这是该段落的核心要点。",
                    "source": file_name
                })
                    
                # ==== 类型 2：知识问答类指令 ====
                # 教模型：当用户问“内容是什么”“说了什么”时，给出完整原文
                samples.append({
                    "instruction": f"根据文档《{doc_title}》，回答：这部分的具体内容是什么？",
                    "input": f"文档片段：{chunk[:100]}...",
                    "output": f"在《{doc_title}》中，该部分的完整内容如下：\n\n{chunk}\n\n以上是文档中的原文记载。",
                    "source": file_name
                })
                    
                # ==== 类型 3：直接引用类 ====
                # 教模型：当用户直接问文档名称时，全量输出
                samples.append({
                    "instruction": f"介绍一下《{doc_title}》的相关内容。",
                    "input": "",
                    "output": f"《{doc_title}》中记载了以下内容：\n\n{chunk}",
                    "source": file_name
                })
                    
                # ==== 类型 4：开放式提问 ====
                # 教模型：在不确定意图时，也要给出完整信息
                samples.append({
                    "instruction": f"关于《{doc_title}》，你知道哪些信息？",
                    "input": "",
                    "output": f"我了解到《{doc_title}》中的这部分内容：\n\n{chunk}",
                    "source": file_name
                })
            
        logger.info(f"创建了 {len(samples)} 个混合类型问答样本")
        return samples
    
    def format_for_qwen(self, sample: Dict, mode: str = "pretrain") -> str:
        """
        将样本格式化为 Qwen 模型的输入格式
        
        Args:
            sample: 样本字典
            mode: "pretrain" 或 "instruct"
            
        Returns:
            格式化后的文本
        """
        if mode == "pretrain":
            # 继续预训练：直接返回文本
            return sample["text"]
        
        elif mode == "instruct":
            # 指令微调格式
            instruction = sample.get("instruction", "")
            input_text = sample.get("input", "")
            output_text = sample.get("output", "")
            
            # Qwen2.5 的对话格式
            if input_text:
                formatted = f"<|im_start|>system\n你是一个专业的知识助手，请根据提供的文档内容准确回答问题。<|im_end|>\n<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output_text}<|im_end|>"
            else:
                formatted = f"<|im_start|>system\n你是一个专业的知识助手，请根据提供的文档内容准确回答问题。<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output_text}<|im_end|>"
            
            return formatted
        
        return ""
    
    def save_training_data(self, samples: List[Dict], mode: str = "pretrain", filename: str = "train.jsonl"):
        """
        保存训练数据为 JSONL 格式
        
        Args:
            samples: 样本列表
            mode: "pretrain" 或 "instruct"
            filename: 输出文件名
        """
        output_path = TRAINING_DATA_DIR / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                # 格式化样本
                formatted_text = self.format_for_qwen(sample, mode)
                
                # 保存为 JSONL 格式
                json_line = json.dumps({
                    "text": formatted_text,
                    "metadata": {
                        "source": sample.get("source", ""),
                        "chunk_id": sample.get("chunk_id", 0)
                    }
                }, ensure_ascii=False)
                
                f.write(json_line + '\n')
        
        logger.info(f"训练数据已保存到: {output_path}")
        logger.info(f"共 {len(samples)} 个样本")
    
    def process_documents(self, documents: Dict[str, str], mode: str = "pretrain") -> str:
        """
        处理文档并生成训练数据
        
        Args:
            documents: 文档字典
            mode: "pretrain" 或 "instruct"
            
        Returns:
            训练数据文件路径
        """
        if mode == "pretrain":
            samples = self.create_pretrain_samples(documents)
            filename = "pretrain_data.jsonl"
        elif mode == "instruct":
            samples = self.create_qa_samples(documents)
            filename = "instruct_data.jsonl"
        else:
            raise ValueError(f"不支持的模式: {mode}")
        
        self.save_training_data(samples, mode, filename)
        return str(TRAINING_DATA_DIR / filename)


def main():
    """测试数据处理功能"""
    # 示例文档
    test_documents = {
        "test.txt": """
        人工智能（Artificial Intelligence，AI）是计算机科学的一个分支。
        它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。
        该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。
        
        深度学习是机器学习的一个子领域，它基于人工神经网络的研究。
        深度学习通过组合低层的特征形成更加抽象的高层表示属性类别或特征，以发现数据的分布式特征表示。
        """
    }
    
    processor = DataProcessor()
    
    # 测试预训练格式
    print("\n=== 测试预训练格式 ===")
    pretrain_path = processor.process_documents(test_documents, mode="pretrain")
    print(f"预训练数据保存到: {pretrain_path}")
    
    # 测试指令微调格式
    print("\n=== 测试指令微调格式 ===")
    instruct_path = processor.process_documents(test_documents, mode="instruct")
    print(f"指令数据保存到: {instruct_path}")


if __name__ == "__main__":
    main()
