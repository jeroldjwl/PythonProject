# RTX 5060 Ti 8GB 显存优化配置说明

本文档说明了针对 8GB 显存 GPU（如 RTX 5060 Ti）进行的优化配置。

## 主要优化策略

### 1. LoRA 配置优化
```python
# 原始配置
"r": 16
"target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# 优化后配置（8GB 显存）
"r": 8  # 降低 LoRA 秩，减少可训练参数
"target_modules": ["q_proj", "v_proj"]  # 仅微调注意力层的 Q 和 V
```

**说明**：
- LoRA 秩从 16 降至 8，减少约 50% 的可训练参数
- 目标模块从 7 个减少到 2 个，大幅降低显存占用
- 对于小规模知识注入，这样的配置通常已足够

### 2. 训练参数优化
```python
# 原始配置
"per_device_train_batch_size": 2
"gradient_accumulation_steps": 8
"max_seq_length": 2048

# 优化后配置（8GB 显存）
"per_device_train_batch_size": 1  # 批次大小降为 1
"gradient_accumulation_steps": 16  # 增加梯度累积
"max_seq_length": 1024  # 序列长度减半
"gradient_checkpointing": True  # 启用梯度检查点
"optim": "adamw_8bit"  # 使用 8-bit 优化器
```

**说明**：
- 批次大小降为 1，但通过增加梯度累积步数保持有效批次大小为 16
- 序列长度从 2048 降至 1024，显存占用减少约 50%
- 梯度检查点以计算时间换显存空间（约节省 30-40% 显存）
- 8-bit 优化器相比标准 AdamW 节省约 75% 的优化器状态显存

### 3. 数据处理优化
```python
# 原始配置
"chunk_size": 1000
"chunk_overlap": 200

# 优化后配置（8GB 显存）
"chunk_size": 512  # 匹配 max_seq_length
"chunk_overlap": 100
```

**说明**：
- 文档切分大小与训练序列长度对齐
- 避免过长的文本块导致截断

### 4. vLLM 推理优化
```python
# 原始配置
"gpu_memory_utilization": 0.9
"max_model_len": 4096
"dtype": "bfloat16"

# 优化后配置（8GB 显存）
"gpu_memory_utilization": 0.75  # 降低显存利用率
"max_model_len": 2048  # 最大长度减半
"dtype": "float16"  # 使用 float16
"enforce_eager": True  # 强制 eager 模式
```

**说明**：
- 显存利用率降至 75%，为系统和其他进程预留空间
- 最大模型长度从 4096 降至 2048
- float16 在多数 GPU 上兼容性更好
- eager 模式禁用 CUDA 图优化，减少显存占用（会略微降低性能）

## 预期显存占用

### 训练阶段
- **基础模型加载（4-bit）**: ~3.5GB
- **LoRA 参数**: ~0.2GB
- **优化器状态（8-bit）**: ~0.4GB
- **梯度和激活**: ~2.5GB
- **其他开销**: ~0.5GB
- **总计**: ~7.1GB（留有 0.9GB 余量）

### 推理阶段
- **模型加载**: ~3.8GB
- **KV Cache**: ~2.5GB
- **其他开销**: ~0.5GB
- **总计**: ~6.8GB

## 性能影响

### 训练速度
- 由于启用梯度检查点，训练速度可能降低 20-30%
- 批次大小为 1 会降低 GPU 利用率，但通过梯度累积可以保持训练稳定性
- 预计总训练时间增加约 40-60%

### 模型效果
- LoRA 秩降低和目标模块减少会轻微影响微调效果
- 对于小规模知识注入（<100 个文档），影响可接受
- 建议适当增加训练轮数（3-5 轮）以补偿

### 推理速度
- enforce_eager 模式会降低约 10-15% 的推理吞吐量
- 最大序列长度限制会影响处理长文本的能力
- 对于大多数问答场景，2048 长度已足够

## 进一步优化建议

### 如果仍然遇到 OOM（显存不足）

1. **进一步降低序列长度**
```python
"max_seq_length": 768  # 或 512
```

2. **使用更激进的梯度检查点**
```python
# 在 trainer.py 中
self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
```

3. **减少保存频率**
```python
"save_steps": 200  # 减少检查点保存次数
```

4. **禁用日志记录的中间结果**
```python
"logging_steps": 20
```

### 如果显存有余量

如果运行顺利且发现显存占用较低（如 <6GB），可以适当放宽限制：

1. **增加批次大小**
```python
"per_device_train_batch_size": 2
"gradient_accumulation_steps": 8
```

2. **增加序列长度**
```python
"max_seq_length": 1536
```

3. **增加 LoRA 秩**
```python
"r": 12
```

## 监控与调试

### 查看显存使用
```python
import torch
print(f"已分配显存: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"缓存显存: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
```

### 训练时监控
```bash
# 在另一个终端运行
watch -n 1 nvidia-smi
```

### 如果出现 OOM 错误
1. 检查是否有其他程序占用显存
2. 尝试重启 Python 进程清空显存缓存
3. 考虑进一步降低上述参数

## 总结

通过以上优化，Qwen2.5-7B 模型可以在 RTX 5060 Ti 8GB 显存上成功进行微调和推理。虽然会有一定的性能妥协，但对于知识库训练场景来说，这些优化是可接受的。

如有问题，建议先以最保守的配置运行，确认成功后再逐步放宽限制。
