"""
Qwen 知识库训练系统
用于本地化部署 Qwen 模型并基于本地文档进行继续预训练
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .config import *
from .document_parser import DocumentParser
from .data_processor import DataProcessor
from .trainer import QwenTrainer
from .inference_server import VLLMInferenceServer
from .test_knowledge import KnowledgeTester

__all__ = [
    "DocumentParser",
    "DataProcessor",
    "QwenTrainer",
    "VLLMInferenceServer",
    "KnowledgeTester",
]
