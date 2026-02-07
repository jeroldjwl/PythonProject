"""
模型训练模块
使用 LoRA 进行参数高效微调
"""
import logging
import torch
import os
import gc
from pathlib import Path
from typing import Optional
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .config import (
    BASE_MODEL_NAME,
    LORA_CONFIG,
    TRAINING_CONFIG,
    CHECKPOINT_DIR,
    FINAL_MODEL_DIR,
    MODEL_CACHE_DIR,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QwenTrainer:
    """Qwen 模型训练器"""
    
    def __init__(self, model_name: str = BASE_MODEL_NAME, use_4bit: bool = True):
        """
        初始化训练器
        
        Args:
            model_name: 模型名称或路径
            use_4bit: 是否使用 4-bit 量化
        """
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.tokenizer = None
        self.model = None
        
    def load_tokenizer(self):
        """仅加载分词器"""
        logger.info(f"正在加载分词器: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            cache_dir=str(MODEL_CACHE_DIR)
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        logger.info("分词器加载完成")

    def load_model(self):
        """仅加载模型"""
        logger.info(f"正在加载模型: {self.model_name}")
        
        # 优化显存碎片管理
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        torch.cuda.empty_cache()
        gc.collect()
        
        if self.use_4bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                cache_dir=str(MODEL_CACHE_DIR),
                low_cpu_mem_usage=True,
                torch_dtype=torch.float16
            )
            
            logger.info("手动准备 k-bit 训练环境")
            for name, param in self.model.named_parameters():
                param.requires_grad = False
            self.model.enable_input_require_grads()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                cache_dir=str(MODEL_CACHE_DIR)
            )
        logger.info("模型加载完成")

    def apply_lora(self):
        """应用 LoRA 配置"""
        logger.info("应用 LoRA 配置")
        
        lora_config = LoraConfig(
            r=LORA_CONFIG["r"],
            lora_alpha=LORA_CONFIG["lora_alpha"],
            lora_dropout=LORA_CONFIG["lora_dropout"],
            target_modules=LORA_CONFIG["target_modules"],
            bias=LORA_CONFIG["bias"],
            task_type=LORA_CONFIG["task_type"],
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
        # 启用梯度检查点以节省显存
        if TRAINING_CONFIG.get("gradient_checkpointing", False):
            self.model.enable_input_require_grads()
            logger.info("已启用梯度检查点")
        
        self.model.print_trainable_parameters()
    
    def prepare_dataset(self, data_path: str, mode: str = "pretrain"):
        """
        准备训练数据集
        """
        logger.info(f"加载数据集: {data_path}, 模式: {mode}")
        
        # 加载 JSONL 数据
        dataset = load_dataset('json', data_files=data_path, split='train')
        logger.info(f"数据集大小: {len(dataset)}")
        
        # 预处理函数
        def tokenize_function(examples):
            tokenized = self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=TRAINING_CONFIG["max_seq_length"],
                padding=False,  # 不在这里填充，留给 Data Collator 动态填充
                return_tensors=None,
                add_special_tokens=True
            )
            
            # 确保 attention_mask 存在
            if "attention_mask" not in tokenized:
                tokenized["attention_mask"] = [[1] * len(ids) for ids in tokenized["input_ids"]]
            
            # 如果是指令模式，尝试对 Prompt 部分进行 Mask
            if mode == "instruct":
                input_ids_list = tokenized["input_ids"]
                labels_list = []
                
                for input_ids in input_ids_list:
                    labels = list(input_ids)
                    # 寻找 assistant 标记的位置
                    # Qwen2 的 assistant 标志通常是 <|im_start|>assistant\n
                    # 对应的 token 序列大概是: 151644, 77091, 198 (具体取决于 tokenizer)
                    # 我们通过寻找文本中的 assistant 之后的部分来保留标签
                    text = self.tokenizer.decode(input_ids)
                    if "<|im_start|>assistant\n" in text:
                        prompt_part = text.split("<|im_start|>assistant\n")[0] + "<|im_start|>assistant\n"
                        prompt_ids = self.tokenizer.encode(prompt_part, add_special_tokens=False)
                        prompt_len = len(prompt_ids)
                        # 将 Prompt 部分设为 -100 (忽略计算)
                        for i in range(min(prompt_len, len(labels))):
                            labels[i] = -100
                    labels_list.append(labels)
                tokenized["labels"] = labels_list
            else:
                # 预训练模式，全量计算
                tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
                
            return tokenized

        try:
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True,
                batch_size=50,
                remove_columns=dataset.column_names,
                desc=f"Tokenizing dataset in {mode} mode",
                num_proc=1
            )
        except Exception as e:
            logger.error(f"Error tokenizing dataset: {e}")
            raise

        logger.info("数据集预处理完成")
        return tokenized_dataset
    
    def train(self, train_dataset, output_dir: Optional[Path] = None):
        """
        训练模型
        
        Args:
            train_dataset: 训练数据集
            output_dir: 输出目录
        """
        if output_dir is None:
            output_dir = CHECKPOINT_DIR
        
        logger.info("开始训练")
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=TRAINING_CONFIG["num_train_epochs"],
            per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
            gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
            learning_rate=TRAINING_CONFIG["learning_rate"],
            warmup_steps=TRAINING_CONFIG["warmup_steps"],
            logging_steps=TRAINING_CONFIG["logging_steps"],
            save_steps=TRAINING_CONFIG["save_steps"],
            save_strategy=TRAINING_CONFIG["save_strategy"],
            fp16=TRAINING_CONFIG["fp16"],
            optim=TRAINING_CONFIG["optim"],
            gradient_checkpointing=TRAINING_CONFIG.get("gradient_checkpointing", False),  # 梯度检查点
            report_to="none",  # 不使用外部日志工具
            remove_unused_columns=False,
            max_grad_norm=1.0,  # 梯度裁剪，防止梯度爆炸
        )
        
        # 数据整理器 - 使用支持动态填充的 Data Collator
        from transformers import default_data_collator
        
        # 自定义 Data Collator 以支持 labels 的动态填充
        def custom_data_collator(features):
            # 找到最大长度
            max_length = max(len(f["input_ids"]) for f in features)
            
            # 填充所有特征
            batch = {}
            for key in features[0].keys():
                if key == "input_ids":
                    batch[key] = []
                    for f in features:
                        padded = f[key] + [self.tokenizer.pad_token_id] * (max_length - len(f[key]))
                        batch[key].append(padded)
                elif key == "labels":
                    batch[key] = []
                    for f in features:
                        # labels 用 -100 填充（忽略损失计算）
                        padded = f[key] + [-100] * (max_length - len(f[key]))
                        batch[key].append(padded)
                elif key == "attention_mask":
                    batch[key] = []
                    for f in features:
                        padded = f[key] + [0] * (max_length - len(f[key]))
                        batch[key].append(padded)
            
            # 转换为 tensor
            import torch
            for key in batch:
                batch[key] = torch.tensor(batch[key], dtype=torch.long)
            
            return batch
        
        # 创建训练器
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=custom_data_collator,  # 使用自定义 Data Collator
        )
        
        # 开始训练
        trainer.train()
        
        logger.info("训练完成")
        
        # 保存最终模型
        logger.info(f"保存模型到: {FINAL_MODEL_DIR}")
        trainer.save_model(str(FINAL_MODEL_DIR))
        self.tokenizer.save_pretrained(str(FINAL_MODEL_DIR))
        
        return trainer
    
    def run_training_pipeline(self, data_path: str, mode: str = "pretrain"):
        """
        优化后的训练流程：先处理数据，再加载模型，最大限度节省 RAM
        """
        import psutil
        import os
        
        # 显示当前内存和显存状态
        process = psutil.Process(os.getpid())
        ram_before = process.memory_info().rss / (1024**3)  # GB
        logger.info(f"📊 训练前 RAM 占用: {ram_before:.2f} GB")
        
        if torch.cuda.is_available():
            vram_before = torch.cuda.memory_allocated() / (1024**3)
            logger.info(f"📊 训练前 VRAM 占用: {vram_before:.2f} GB")
        
        # 1. 仅加载分词器
        self.load_tokenizer()
        
        # 2. 准备数据集（此时 RAM 占用最小）
        train_dataset = self.prepare_dataset(data_path, mode)
        
        # 强制清理预处理产生的临时内存
        gc.collect()
        torch.cuda.empty_cache()
        
        ram_after_data = process.memory_info().rss / (1024**3)
        logger.info(f"📊 数据处理后 RAM 占用: {ram_after_data:.2f} GB (增加 {ram_after_data - ram_before:.2f} GB)")
        
        # 3. 加载模型
        logger.info("⚠️ 即将加载模型，请确保系统剩余内存至少 10GB")
        self.load_model()
        
        if torch.cuda.is_available():
            vram_after_model = torch.cuda.memory_allocated() / (1024**3)
            logger.info(f"📊 模型加载后 VRAM 占用: {vram_after_model:.2f} GB")
        
        # 4. 应用 LoRA
        self.apply_lora()
        
        if torch.cuda.is_available():
            vram_after_lora = torch.cuda.memory_allocated() / (1024**3)
            logger.info(f"📊 LoRA 应用后 VRAM 占用: {vram_after_lora:.2f} GB")
        
        # 5. 训练
        self.train(train_dataset)
        
        logger.info("训练流程完成！")


def main():
    """训练脚本入口"""
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python -m qwen_knowledge_trainer.trainer <data_path> [mode]")
        print("  data_path: 训练数据文件路径")
        print("  mode: pretrain 或 instruct (默认: pretrain)")
        sys.exit(1)
    
    data_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "pretrain"
    
    trainer = QwenTrainer()
    trainer.run_training_pipeline(data_path, mode)


if __name__ == "__main__":
    main()
