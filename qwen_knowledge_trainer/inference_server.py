"""
vLLM 推理服务模块
使用 vLLM 部署微调后的模型进行高效推理
"""
import logging
from typing import List, Dict, Optional
from pathlib import Path

from .config import VLLM_CONFIG, FINAL_MODEL_DIR, BASE_MODEL_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VLLMInferenceServer:
    """vLLM 推理服务"""
    
    def __init__(self, model_path: Optional[str] = None, merge_lora: bool = False):
        """
        初始化推理服务
        
        Args:
            model_path: 模型路径（如果为 None，使用配置中的最终模型路径）
            merge_lora: 是否合并 LoRA 权重（推荐在推理前合并）
        """
        self.model_path = model_path or str(FINAL_MODEL_DIR)
        self.merge_lora = merge_lora
        self.llm = None
        
    def merge_lora_weights(self, base_model_path: str, adapter_path: str, output_path: str):
        """
        合并 LoRA 权重到基础模型 (针对低内存环境优化)
        """
        import torch
        import gc
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        
        logger.info("正在执行深度内存清理...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        logger.info(f"正在从磁盘加载基础模型 (FP16): {base_model_path}")
        
        # 优化：使用 float16 并开启 low_cpu_mem_usage 以节省 RAM
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16, # 强制 FP16，占用 14GB
            device_map="cpu", 
            trust_remote_code=True,
            low_cpu_mem_usage=True # 极其关键：避免一次性占用两倍内存
        )
        
        logger.info("正在加载 LoRA 权重...")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        
        logger.info("正在合并权重 (这可能需要 1-2 分钟)...")
        merged_model = model.merge_and_unload()
        
        logger.info(f"正在保存合并后的模型至: {output_path}")
        # 优化：通过设置分片大小，降低保存时的内存峰值
        merged_model.save_pretrained(
            output_path, 
            safe_serialization=True,
            max_shard_size="2GB" # 分片保存，降低瞬时内存占用
        )
        
        # 保存分词器
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        tokenizer.save_pretrained(output_path)
        
        # 释放内存
        del base_model
        del model
        del merged_model
        gc.collect()
        
        logger.info(f"LoRA 权重合并成功！已释放内存。")
        return output_path
    
    def start_server(self):
        """启动 vLLM 推理服务器（作为独立进程）"""
        import subprocess
        import os
        import sys
        from pathlib import Path
        
        logger.info("启动 vLLM 推理服务器")
        
        # 优化：设置显存碎片管理
        env = os.environ.copy()
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        
        # 检测模型类型：是否为 LoRA Adapter
        model_path_obj = Path(self.model_path)
        is_lora_adapter = (model_path_obj / "adapter_config.json").exists()
        
        if is_lora_adapter:
            logger.info("检测到 LoRA Adapter，将使用 vLLM 原生 LoRA 加载模式（无需合并）")
            # 获取基础模型路径
            from .config import BASE_MODEL_NAME
            base_model = BASE_MODEL_NAME
            adapter_path = str(model_path_obj)
            
            cmd = [
                sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", base_model,  # 加载基础模型
                "--served-model-name", "qwen-local",
                "--host", str(VLLM_CONFIG["host"]),
                "--port", str(VLLM_CONFIG["port"]),
                "--tensor-parallel-size", str(VLLM_CONFIG["tensor_parallel_size"]),
                "--gpu-memory-utilization", str(VLLM_CONFIG["gpu_memory_utilization"]),
                "--max-model-len", str(VLLM_CONFIG["max_model_len"]),
                "--dtype", str(VLLM_CONFIG["dtype"]),
                "--trust-remote-code",
                "--max-num-seqs", str(VLLM_CONFIG.get("max_num_seqs", 1)),
                "--block-size", str(VLLM_CONFIG.get("block_size", 16)),
                "--swap-space", "4",
                "--enable-lora",  # 启用 LoRA
                "--max-lora-rank", "32",  # 设置最大支持的 Rank 为 32
                "--lora-modules", f"qwen-lora={adapter_path}",  # 指定 LoRA 模块
            ]
        else:
            # 完整模型加载
            cmd = [
                sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(self.model_path),
                "--served-model-name", "qwen-local",
                "--host", str(VLLM_CONFIG["host"]),
                "--port", str(VLLM_CONFIG["port"]),
                "--tensor-parallel-size", str(VLLM_CONFIG["tensor_parallel_size"]),
                "--gpu-memory-utilization", str(VLLM_CONFIG["gpu_memory_utilization"]),
                "--max-model-len", str(VLLM_CONFIG["max_model_len"]),
                "--dtype", str(VLLM_CONFIG["dtype"]),
                "--trust-remote-code",
                "--max-num-seqs", str(VLLM_CONFIG.get("max_num_seqs", 1)),
                "--block-size", str(VLLM_CONFIG.get("block_size", 16)),
                "--swap-space", "4",
            ]
        
        # 添加量化参数
        if VLLM_CONFIG.get("quantization"):
            cmd.extend(["--quantization", VLLM_CONFIG["quantization"]])
        if VLLM_CONFIG.get("load_format"):
            cmd.extend(["--load-format", VLLM_CONFIG["load_format"]])
        
        # 如果配置了 enforce_eager，添加该参数
        if VLLM_CONFIG.get("enforce_eager", False):
            cmd.append("--enforce-eager")
        
        logger.info(f"执行命令: {' '.join(cmd)}")
        logger.info(f"服务将在 http://{VLLM_CONFIG['host']}:{VLLM_CONFIG['port']} 启动")
        
        # 启动服务
        process = subprocess.Popen(cmd, env=env)
        
        return process
    
    def load_model_for_inference(self):
        """加载模型用于直接推理（不启动服务器）"""
        try:
            from vllm import LLM, SamplingParams
        except ImportError as e:
            logger.error(f"导入 vLLM 失败: {e}")
            raise ImportError(f"请确认已安装 vLLM 且环境正确。报错信息: {e}")
        
        import os
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        
        logger.info(f"加载模型: {self.model_path}")
        
        # 获取量化配置
        quantization = VLLM_CONFIG.get("quantization")
        load_format = VLLM_CONFIG.get("load_format")
        
        self.llm = LLM(
            model=self.model_path,
            tensor_parallel_size=VLLM_CONFIG["tensor_parallel_size"],
            gpu_memory_utilization=VLLM_CONFIG["gpu_memory_utilization"],
            max_model_len=VLLM_CONFIG["max_model_len"],
            dtype=VLLM_CONFIG["dtype"],
            trust_remote_code=True,
            quantization=quantization,
            load_format=load_format,
            enforce_eager=VLLM_CONFIG.get("enforce_eager", False),
            max_num_seqs=VLLM_CONFIG.get("max_num_seqs", 1),
            block_size=VLLM_CONFIG.get("block_size", 16),
            swap_space=4
        )
        
        logger.info("模型加载完成")
    
    def generate(
        self,
        prompts: List[str],
        max_tokens: int = 256, # 降低默认生成长度
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_tokens: Optional[List[str]] = None
    ) -> List[str]:
        """
        生成文本
        
        Args:
            prompts: 提示列表
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: top-p 采样参数
            stop_tokens: 停止词列表
            
        Returns:
            生成的文本列表
        """
        if self.llm is None:
            self.load_model_for_inference()
        
        from vllm import SamplingParams
        
        # 设置停止词
        if stop_tokens is None:
            stop_tokens = ["<|im_end|>", "<|endoftext|>"]
        
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop_tokens,
        )
        
        # 生成
        outputs = self.llm.generate(prompts, sampling_params)
        
        # 提取生成的文本
        results = []
        for output in outputs:
            generated_text = output.outputs[0].text
            results.append(generated_text)
        
        return results
    
    def query(self, question: str, system_prompt: Optional[str] = None) -> str:
        """
        单个问题查询
        
        Args:
            question: 用户问题
            system_prompt: 系统提示（可选）
            
        Returns:
            模型回答
        """
        # 构建 Qwen 格式的 prompt
        if system_prompt is None:
            system_prompt = "你是一个专业的知识助手，请根据你学习的文档内容准确回答问题。"
        
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        
        results = self.generate([prompt])
        
        return results[0] if results else ""


class OpenAIAPIClient:
    """使用 OpenAI API 格式与 vLLM 服务器通信"""
    
    def __init__(self, base_url: str = None, api_key: str = "EMPTY"):
        """
        初始化客户端
        
        Args:
            base_url: API 基础 URL
            api_key: API 密钥（vLLM 不需要真实密钥）
        """
        if base_url is None:
            base_url = f"http://{VLLM_CONFIG['host']}:{VLLM_CONFIG['port']}/v1"
        
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 OpenAI Python SDK: pip install openai")
        
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """
        聊天接口
        
        Args:
            messages: 消息列表，格式: [{"role": "user", "content": "..."}]
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            
        Returns:
            助手回复
        """
        response = self.client.chat.completions.create(
            model=self.model_path if hasattr(self, 'model_path') else "default",
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        
        return response.choices[0].message.content


def main():
    """测试推理服务"""
    import sys
    
    if len(sys.argv) < 2:
        print("用法:")
        print("  启动服务器: python -m qwen_knowledge_trainer.inference_server start [model_path]")
        print("  测试推理:   python -m qwen_knowledge_trainer.inference_server test [model_path]")
        sys.exit(1)
    
    mode = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    server = VLLMInferenceServer(model_path)
    
    if mode == "start":
        # 启动服务器
        process = server.start_server()
        logger.info("服务器已启动，按 Ctrl+C 停止")
        try:
            process.wait()
        except KeyboardInterrupt:
            logger.info("正在停止服务器...")
            process.terminate()
    
    elif mode == "test":
        # 测试推理
        test_questions = [
            "请介绍一下你学习的文档内容",
            "文档中有哪些关键信息？",
        ]
        
        for question in test_questions:
            print(f"\n问题: {question}")
            answer = server.query(question)
            print(f"回答: {answer}")


if __name__ == "__main__":
    main()
