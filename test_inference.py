from transformers import AutoTokenizer, pipeline
import torch
from peft import PeftModel, PeftConfig

local_model_path = "./local_qwen_model"
adapter_path = "./fine-tuned-product-model"

tokenizer = AutoTokenizer.from_pretrained(local_model_path)
tokenizer.pad_token = tokenizer.eos_token

# Use pipeline with the adapter path
# pipeline usually handles PEFT models if the path contains adapter_config.json
pipe = pipeline("text-generation", model=adapter_path, tokenizer=tokenizer, device="cuda:0")

def ask_model_correct(question, context=""):
    # Using the same format as training
    prompt = f"<|im_start|>user\n{question}\n{context}<|im_end|>\n<|im_start|>assistant\n"
    
    result = pipe(prompt, max_new_tokens=512, do_sample=True, temperature=0.7, repetition_penalty=1.1)
    generated_text = result[0]['generated_text']
    
    # Extract only the assistant's part
    if "<|im_start|>assistant\n" in generated_text:
        return generated_text.split("<|im_start|>assistant\n")[-1].split("<|im_end|>")[0].strip()
    return generated_text

if __name__ == '__main__':
    print("Testing with correct prompt format:")
    print(ask_model_correct("这款产品的目标用户是谁？"))
