# This is a sample Python script.

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer,DataCollatorForLanguageModeling

from peft import LoraConfig, get_peft_model, TaskType
import torch
from datasets import load_dataset
from transformers import pipeline

# 2. 加载模型和分词器
model_name = "Qwen/Qwen1.5-1.8B"
local_model_path = "./local_qwen_model"  # 你下载的文件夹路径
tokenizer = AutoTokenizer.from_pretrained(local_model_path)
tokenizer.pad_token = tokenizer.eos_token  # 设置填充令牌

model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    load_in_4bit=True,  # 使用4位量化节省显存
    device_map="auto",
    torch_dtype=torch.bfloat16
)

# 3. 使用LoRA进行参数高效微调
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,  # LoRA秩
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]  # 针对Qwen模型的注意力层
)
model = get_peft_model(model, peft_config)

# 2. 定义预处理函数
def preprocess_function(examples):
    # 关键：将你的数据集文本列组合成一个“提示”
    # 假设你想用 'instruction' 和 'input' 作为输入，'output' 作为标签
    prompts = []
    for instr, inp, out in zip(examples['instruction'], examples['input'], examples['output']):
        # 根据你的任务调整提示模板，这是指令微调常见格式
        #prompt = f"Instruction: {instr}\nInput: {inp}\nOutput:"
        prompt = f"<|im_start|>user\n{instr}\n{inp}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>"
        prompts.append(prompt)

    # 用分词器处理
    tokenized = tokenizer(prompts,
                          truncation=True,
                          padding=True,
                          max_length=512,
                          return_tensors='pt'
                          )
    labels = tokenized['input_ids'].clone()
    labels[tokenized['attention_mask'] == 0] = -100

    # 创建标签（假设你想让模型学习生成 'output'）
    #with tokenizer.as_target_tokenizer():
    #    labels = tokenizer(examples['output'], truncation=True, padding=True, max_length=512, return_tensors='pt')

    #model_inputs["labels"] = labels["input_ids"]
    #return model_inputs
    return {
        'input_ids': tokenized['input_ids'].tolist(),      # 二维列表: [batch_size, seq_len]
        'attention_mask': tokenized['attention_mask'].tolist(),
        'labels': labels.tolist()
    }

# 4. 加载并预处理数据集
#def format_data(example):
#    # 将指令、输入、输出组合成模型训练的文本格式
#    text = f"Instruction: {example['instruction']}\n"
#    if example['input']:
#        text += f"Input: {example['input']}\n"
#    text += f"Output: {example['output']}"
#    return {"text": text}
#dataset = dataset.map(format_data)

dataset = load_dataset('json', data_files='prd_sft_data.jsonl', split='train')
for item in dataset:
    print(f"Instruction: {item['instruction']}")
    print(f"Input: {item['input']}")
    print(f"Output: {item['output']}")
    print("-" * 80)


tokenized_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names )

# 5. 验证预处理结果
print("处理后的数据集列名:", tokenized_dataset.column_names)
print("第一条数据示例（查看关键字段）:")
print({k: (v[:5] if isinstance(v, list) else v) for k, v in tokenized_dataset[0].items()})

# 5. 定义训练参数
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=50,             # 增加 Epochs，小数据集需要更多轮次
    per_device_train_batch_size=2,   # 减小 Batch Size，增加更新步数
    gradient_accumulation_steps=1,    # 减小梯度累积
    warmup_steps=5,
    logging_steps=1,                 # 每一轮都记录
    save_strategy="epoch",
    learning_rate=1e-4,              # 稍微降低学习率以更稳定地收敛
    fp16=True,
    remove_unused_columns=False,
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

# 6. 开始训练
trainer.train()
model.save_pretrained("./fine-tuned-product-model")


# 加载微调后的模型
pipe = pipeline("text-generation", model="./fine-tuned-product-model", tokenizer=tokenizer, device="cuda:0")


def ask_model(question, context=""):
    # Using the same format as training
    prompt = f"<|im_start|>user\n{question}\n{context}<|im_end|>\n<|im_start|>assistant\n"

    # 添加 stop_sequences 列表，虽然 pipeline 可能不直接支持所有版本，但在后处理中我们会用到
    result = pipe(prompt, max_new_tokens=512, do_sample=True, temperature=0.7, repetition_penalty=1.1)
    generated_text = result[0]['generated_text']

    # 1. 提取 Assistant 之后的内容
    if "<|im_start|>assistant\n" in generated_text:
        response = generated_text.split("<|im_start|>assistant\n")[-1]
    else:
        response = generated_text

    # 2. 增强型截断：处理模型未能生成 <|im_end|> 而是直接生成 Human/User/Assistant 的情况
    stop_words = ["<|im_end|>", "Human:", "User:", "Assistant:", "<|im_start|>"]
    for word in stop_words:
        if word in response:
            response = response.split(word)[0]

    return response.strip()

# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    # 测试案例
    print(ask_model("这款产品的目标用户是谁？"))
    # 预期输出：主要面向25-45岁的科技爱好者、中高收入家庭，尤其是已有至少3件智能设备的用户。

    #print(ask_model("它如何帮助我实现节能？", context="产品支持智能场景和设备统一管理"))
    # 预期输出：您可以通过设置智能场景（如“睡眠模式”），让产品在夜间自动关闭非必要电器，或根据传感器数据自动调节恒温器，从而实现节能。


# See PyCharm help at https://www.jetbrains.com/help/pycharm/
