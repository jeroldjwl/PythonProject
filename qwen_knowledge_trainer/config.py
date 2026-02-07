"""
配置文件模块
存储项目的所有配置参数
"""
import os
from pathlib import Path

# ========== 项目路径配置 ==========
PROJECT_ROOT = Path(__file__).parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"  # 存放待学习文档的目录
OUTPUT_DIR = PROJECT_ROOT / "outputs"  # 输出目录
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"  # 模型缓存目录

# 子目录
PARSED_DATA_DIR = OUTPUT_DIR / "parsed_data"  # 解析后的文档数据
TRAINING_DATA_DIR = OUTPUT_DIR / "training_data"  # 训练数据集
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"  # 训练检查点
FINAL_MODEL_DIR = OUTPUT_DIR / "final_model"  # 最终微调模型

# 创建必要的目录
for dir_path in [KNOWLEDGE_BASE_DIR, OUTPUT_DIR, PARSED_DATA_DIR, 
                 TRAINING_DATA_DIR, CHECKPOINT_DIR, FINAL_MODEL_DIR, MODEL_CACHE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ========== 模型配置 ==========
# Qwen2.5-7B 模型路径（可以是本地路径或 HuggingFace 模型名称）
BASE_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
# 如果本地已下载，请修改为本地路径
# BASE_MODEL_NAME = "/path/to/your/local/Qwen2.5-7B-Instruct"

# ========== LoRA 微调配置 ==========
# 针对 32GB RAM + 8GB 显存的稳定配置（保守版）
LORA_CONFIG = {
    "r": 32,  # 降至 32，确保显存绝对安全
    "lora_alpha": 64,
    "lora_dropout": 0.1,
    # 全模块覆盖
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM"
}

# ========== 训练配置 ==========
# 针对 32GB RAM + 8GB 显存的优化配置（平衡版）
TRAINING_CONFIG = {
    "num_train_epochs": 6,
    "per_device_train_batch_size": 1,  # 恢复为 1，确保显存稳定
    "gradient_accumulation_steps": 8,  # 从 4 提升至 8，模拟 batch_size=8 的效果
    "learning_rate": 5e-5,
    "warmup_steps": 100,
    "logging_steps": 5,
    "save_steps": 100,
    "save_strategy": "steps",
    "fp16": True,
    "optim": "adamw_8bit",
    "max_seq_length": 512,
    "gradient_checkpointing": True,
    "dataloader_num_workers": 2,  # 从 4 降至 2，减少内存压力
    "dataloader_pin_memory": True,
}

# ========== 数据处理配置 ==========
# 针对 32GB RAM + 8GB 显存优化
DATA_CONFIG = {
    "chunk_size": 400,  # 恢复至 400，匹配 max_seq_length=512
    "chunk_overlap": 60,  # 恢复至 60，提高上下文连续性
    "supported_formats": [".pdf", ".doc", ".docx", ".txt", ".md"],
    "encoding": "utf-8",
}

# ========== vLLM 推理配置 ==========
# 针对 8GB 显存 + 32GB RAM 的优化配置
VLLM_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.88,  # 略微提高，给 KV Cache 更多空间
    "max_model_len": 2048,           # 从 512 提升至 2048，支持更长对话
    "dtype": "float16",
    "enforce_eager": True,
    "quantization": "bitsandbytes",
    "load_format": "bitsandbytes",
    "block_size": 16,
    "max_num_seqs": 1,
    "swap_space": 8,                 # 利用 32GB RAM，开启 8GB 交换空间
}

# ========== 测试配置 ==========
TEST_CONFIG = {
    "test_questions": [
        "请总结一下文档的主要内容",
        "文档中提到了哪些关键概念？",
        "根据文档内容，解释一下核心思想",
    ],
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.9,
}

# ========== RAG 配置 ==========
RAG_CONFIG = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", # 轻量级模型，适合 8GB 显存
    "vector_db_path": OUTPUT_DIR / "vector_db",
    "top_k": 2,              # 从 3 降至 2，减少上下文长度
    "chunk_size": 300,       # 从 400 降至 300，控制单个片段长度
    "chunk_overlap": 40,     # 从 50 降至 40
}

# ========== 日志配置 ==========
LOGGING_CONFIG = {
    "log_file": OUTPUT_DIR / "training.log",
    "log_level": "INFO",
}
