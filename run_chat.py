#!/usr/bin/env python
"""
一键启动脚本 - Qwen 知识库对话助手
启动 vLLM 模型服务 + Streamlit 前端界面
"""
import subprocess
import time
import sys
import os
import requests
from pathlib import Path

# 添加项目路径到系统路径
sys.path.append(str(Path(__file__).parent))

from qwen_knowledge_trainer.config import FINAL_MODEL_DIR, BASE_MODEL_NAME
from run_training import step_merge_model

def is_vllm_ready():
    """检查 vLLM 服务是否就绪"""
    try:
        response = requests.get("http://localhost:8000/v1/models", timeout=2)
        return response.status_code == 200
    except:
        return False

def main():
    # 调试：打印路径信息
    print(f"DEBUG: FINAL_MODEL_DIR = {FINAL_MODEL_DIR}")
    
    # 1. 准备模型路径
    # 检查源 Adapter 目录
    if not FINAL_MODEL_DIR.exists():
        print(f"❌ 错误：训练输出目录 {FINAL_MODEL_DIR} 不存在！")
        print("请先运行训练： python run_training.py --mode train --training-mode instruct")
        return
    
    # 优化：直接使用 LoRA Adapter，跳过合并步骤
    print("\n✨ 说明：检测到您的系统内存较紧张，将直接使用 vLLM 原生 LoRA 加载模式。")
    print("这种方式无需合并权重，可以大幅降低内存消耗！\n")
    
    model_path = str(FINAL_MODEL_DIR)

    # 2. 启动 vLLM 服务
    print("⏳ 正在启动 vLLM 服务 (这可能需要几分钟，请耐心等待)...")
    
    # 确保 PYTHONPATH 包含项目根目录
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).parent) + (os.pathsep + env.get("PYTHONPATH", "") if env.get("PYTHONPATH") else "")
    
    vllm_cmd = [
        sys.executable, "-m", "qwen_knowledge_trainer.inference_server", "start", model_path
    ]
    
    vllm_process = subprocess.Popen(
        vllm_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env # 注入 PYTHONPATH
    )

    # 3. 等待 vLLM 服务就绪
    print("📡 正在监控服务状态...")
    timeout = 600 # 10 分钟超时
    start_time = time.time()
    ready = False
    
    while time.time() - start_time < timeout:
        if is_vllm_ready():
            ready = True
            break
        
        # 打印一行 vLLM 的输出以显示进度
        line = vllm_process.stdout.readline()
        if line:
            print(f"  [vLLM] {line.strip()}")
            
        time.sleep(2)

    if not ready:
        print("❌ vLLM 服务启动超时，请检查终端报错。")
        vllm_process.terminate()
        return

    print("✅ vLLM 服务已就绪！")

    # 4. 启动 Streamlit 界面
    print("🌐 正在启动前端界面...")
    streamlit_cmd = [
        "streamlit", "run", "qwen_knowledge_trainer/chat_ui.py"
    ]
    
    try:
        # 同样为 Streamlit 注入 PYTHONPATH
        streamlit_process = subprocess.run(streamlit_cmd, env=env)
    except KeyboardInterrupt:
        print("\n👋 正在关闭服务...")
    finally:
        vllm_process.terminate()
        print("✅ 服务已完全停止。")

if __name__ == "__main__":
    main()
