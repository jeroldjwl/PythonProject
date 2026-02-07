# Qwen 知识库训练系统

本项目实现了基于 Qwen2.5-7B 模型的本地知识库训练系统，支持对本地文档（PDF、DOC、DOCX、TXT、Markdown）进行继续预训练，并使用 vLLM 进行高效推理部署。

## 项目结构

```
PythonProject/
├── qwen_knowledge_trainer/      # 核心模块包
│   ├── __init__.py             # 模块初始化
│   ├── config.py               # 配置文件
│   ├── document_parser.py      # 文档解析模块
│   ├── data_processor.py       # 数据预处理模块
│   ├── trainer.py              # 模型训练模块
│   ├── inference_server.py     # vLLM 推理服务
│   └── test_knowledge.py       # 知识测试模块
│
├── run_training.py             # 主入口脚本
├── requirements.txt            # 依赖列表
│
├── knowledge_base/             # 文档存放目录（自动创建）
├── outputs/                    # 输出目录（自动创建）
│   ├── parsed_data/           # 解析后的文档
│   ├── training_data/         # 训练数据集
│   ├── checkpoints/           # 训练检查点
│   └── final_model/           # 最终模型
└── model_cache/               # 模型缓存目录（自动创建）
```

## 功能特性

✅ **多格式文档解析**：支持 PDF、DOC、DOCX、TXT、Markdown 等格式  
✅ **智能文本切分**：自动将长文档切分为适合训练的块  
✅ **LoRA 高效微调**：使用参数高效的 LoRA 方法，节省显存  
✅ **4-bit 量化训练**：支持 4-bit 量化，在消费级 GPU 上训练 7B 模型  
✅ **vLLM 高效推理**：使用 vLLM 引擎进行高性能推理部署  
✅ **自动知识测试**：训练后自动测试模型是否学习了文档知识  

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 如果使用 CUDA，确保安装了对应版本的 PyTorch
# 例如 CUDA 11.8:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. 准备文档

将需要模型学习的文档放入 `knowledge_base/` 目录：

```bash
# 示例
knowledge_base/
├── document1.pdf
├── document2.docx
└── notes.txt
```

### 3. 配置模型路径

编辑 `qwen_knowledge_trainer/config.py`，设置基础模型路径：

```python
# 使用 HuggingFace 自动下载
BASE_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# 或使用本地路径（如果已下载）
# BASE_MODEL_NAME = "/path/to/your/Qwen2.5-7B-Instruct"
```

### 4. 运行训练

```bash
# 运行完整流程（解析文档 -> 训练 -> 测试）
python run_training.py --mode full --doc-dir ./knowledge_base

# 使用继续预训练模式（推荐用于知识学习）
python run_training.py --mode full --training-mode pretrain

# 使用指令微调模式（适合问答任务）
python run_training.py --mode full --training-mode instruct
```

### 5. 测试模型

训练完成后，系统会自动运行测试。也可以单独运行测试：

```bash
python run_training.py --mode test --model-path ./outputs/final_model
```

## 分步执行

### 仅解析文档

```bash
python run_training.py --mode parse --doc-dir ./knowledge_base
```

### 仅训练模型

```bash
python run_training.py --mode train --training-mode pretrain
```

### 仅测试模型

```bash
python run_training.py --mode test --model-path ./outputs/final_model
```

## 使用 vLLM 部署推理服务

### 方法1：启动 OpenAI 兼容 API 服务器

```bash
python -m qwen_knowledge_trainer.inference_server start ./outputs/final_model
```

服务器启动后，可以通过 OpenAI API 格式访问：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="default",
    messages=[
        {"role": "system", "content": "你是专业的知识助手"},
        {"role": "user", "content": "请总结文档内容"}
    ]
)

print(response.choices[0].message.content)
```

### 方法2：直接使用推理类

```python
from qwen_knowledge_trainer import VLLMInferenceServer

server = VLLMInferenceServer("./outputs/final_model")
answer = server.query("请总结文档的主要内容")
print(answer)
```

## 高级配置

### 调整训练参数

编辑 `qwen_knowledge_trainer/config.py` 中的 `TRAINING_CONFIG`：

```python
TRAINING_CONFIG = {
    "num_train_epochs": 3,              # 训练轮数
    "per_device_train_batch_size": 2,   # 批次大小
    "gradient_accumulation_steps": 8,   # 梯度累积
    "learning_rate": 2e-4,              # 学习率
    "max_seq_length": 2048,             # 最大序列长度
}
```

### 调整 LoRA 配置

```python
LORA_CONFIG = {
    "r": 16,                # LoRA 秩（越大效果越好，显存占用越多）
    "lora_alpha": 32,       # LoRA alpha
    "lora_dropout": 0.05,   # Dropout 率
}
```

### 调整文档切分参数

```python
DATA_CONFIG = {
    "chunk_size": 1000,      # 每块字符数
    "chunk_overlap": 200,    # 块之间的重叠
}
```

## 硬件要求

### 最低配置（4-bit 量化训练）
- GPU: NVIDIA GPU with 12GB+ VRAM (如 RTX 3060 12GB)
- RAM: 16GB+
- 存储: 50GB+

### 推荐配置
- GPU: NVIDIA A100/A6000 或 RTX 4090
- RAM: 32GB+
- 存储: 100GB+

## 常见问题

### Q1: 显存不足怎么办？
A: 可以尝试：
1. 减小 `per_device_train_batch_size`
2. 增加 `gradient_accumulation_steps`
3. 减小 `max_seq_length`
4. 使用更小的 LoRA 秩 `r`

### Q2: 如何验证模型是否学到了知识？
A: 运行测试模块会生成 `outputs/test_results.json`，检查：
- `keyword_coverage_rate`（关键词覆盖率）应该较高
- 查看具体的问答结果，看是否包含文档内容

### Q3: 训练时间多久？
A: 取决于文档数量和 GPU 性能，通常：
- 小规模（<10个文档）：30分钟 - 2小时
- 中等规模（10-50个文档）：2-6小时
- 大规模（50+文档）：6小时以上

### Q4: 可以使用 CPU 训练吗？
A: 理论上可以，但不推荐。7B 模型在 CPU 上训练会非常慢（可能需要数天）。

## 注意事项

1. **首次运行**会自动下载 Qwen2.5-7B 模型（约 15GB），请确保网络畅通
2. **文档质量**直接影响训练效果，建议使用高质量、结构化的文档
3. **训练数据量**：建议至少 10 个文档，总文本量 > 50000 字
4. **定期备份**：训练检查点保存在 `outputs/checkpoints/`，建议定期备份

## 技术栈

- **模型**: Qwen2.5-7B-Instruct
- **训练框架**: Transformers + PEFT (LoRA)
- **量化**: bitsandbytes (4-bit)
- **推理引擎**: vLLM
- **文档解析**: PyMuPDF, python-docx

## 许可证

本项目仅供学习和研究使用。Qwen 模型的使用需遵守其官方许可证。

## 联系方式

如有问题或建议，欢迎提交 Issue 或 PR。
