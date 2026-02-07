import streamlit as st
import requests
import json
import time
import os
from pathlib import Path
from typing import List, Dict

# 新增 RAG 引用
from qwen_knowledge_trainer.rag_engine import RAGEngine
from qwen_knowledge_trainer.config import OUTPUT_DIR

# 页面配置
st.set_page_config(
    page_title="Qwen 知识库对话助手 (微调+RAG)",
    page_icon="🤖",
    layout="wide"
)

# 初始化 RAG 引擎
if "rag_engine" not in st.session_state:
    with st.spinner("正在初始化 RAG 引擎..."):
        st.session_state.rag_engine = RAGEngine()

# 初始化会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# 配置
VLLM_API_URL = "http://localhost:8000/v1/chat/completions"

def get_model_response(messages: List[Dict[str, str]]):
    """通过 API 获取模型回答"""
    payload = {
        "model": "qwen-local",
        "messages": messages,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,  # 从 256 提升至 512，支持更长回答
        "stream": True
    }
    
    try:
        response = requests.post(VLLM_API_URL, json=payload, stream=True, timeout=120)
        if response.status_code != 200:
            error_msg = response.text
            st.error(f"模型服务报错 (HTTP {response.status_code}): {error_msg}")
            return None
        
        response.raise_for_status()
        
        full_response = ""
        placeholder = st.empty()
        
        # 处理流式响应
        for line in response.iter_lines():
            if line:
                line_str = line.decode("utf-8")
                if line_str.startswith("data: "):
                    data_content = line_str[6:]
                    if data_content == "[DONE]":
                        break
                    
                    try:
                        chunk = json.loads(data_content)
                        if "choices" in chunk and len(chunk["choices"]) > 0:
                            content = chunk["choices"][0].get("delta", {}).get("content", "")
                            full_response += content
                            placeholder.markdown(full_response + "▌")
                    except json.JSONDecodeError:
                        continue
        
        placeholder.markdown(full_response)
        return full_response
        
    except requests.exceptions.RequestException as e:
        st.error(f"连接模型服务失败: {e}\n请检查 vLLM 服务是否已启动。")
        return None

# 侧边栏
with st.sidebar:
    st.title("⚙️ 功能配置")
    st.markdown("---")
    
    # 文件上传功能
    st.subheader("📁 上传本地文档 (RAG)")
    uploaded_file = st.file_uploader("选择文件 (PDF/DOCX/TXT/MD)", type=["pdf", "docx", "txt", "md"])
    
    if uploaded_file is not None:
        if uploaded_file.name not in st.session_state.uploaded_files:
            with st.spinner(f"正在解析并向量化: {uploaded_file.name}"):
                # 临时保存文件
                temp_dir = OUTPUT_DIR / "temp_uploads"
                temp_dir.mkdir(exist_ok=True)
                temp_path = temp_dir / uploaded_file.name
                
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # 处理文件
                success = st.session_state.rag_engine.process_and_add_file(str(temp_path))
                if success:
                    st.session_state.uploaded_files.append(uploaded_file.name)
                    st.success(f"已成功加载: {uploaded_file.name}")
                else:
                    st.error("文件解析失败")
    
    if st.session_state.uploaded_files:
        st.write("**已加载的 RAG 文档:**")
        for f in st.session_state.uploaded_files:
            st.text(f"• {f}")
        if st.button("清空所有 RAG 文档"):
            st.session_state.rag_engine.clear_db()
            st.session_state.uploaded_files = []
            st.rerun()

    st.markdown("---")
    st.info("模式：微调知识 + 实时文档 RAG")
    if st.button("清除聊天记录"):
        st.session_state.messages = []
        st.rerun()

# 主界面
st.title("🤖 Qwen 知识库对话助手")
st.markdown("---")

# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 获取模型回答
    with st.chat_message("assistant"):
        # 1. RAG 检索上下文
        context = st.session_state.rag_engine.query(prompt)
        
        # 2. 智能裁剪历史消息，保留最近 3 轮对话（避免超出 max_model_len）
        max_history_turns = 3
        recent_messages = st.session_state.messages[-(max_history_turns * 2):] if len(st.session_state.messages) > max_history_turns * 2 else st.session_state.messages
        
        # 3. 构建增强型 Prompt
        if context:
            system_content = f"""你是一个经过本地知识库微调训练的专业助手。你已经深度学习了大量业务文档和专业知识。

【任务要求】：
1. **优先激活你的微调记忆**：回忆你在训练时学到的相关背景知识、概念定义、业务逻辑。
2. **结合实时检索内容**：以下是从用户上传文档中检索到的最新相关片段，作为补充参考。
3. **深度融合回答**：将你的微调知识（长期记忆）与检索片段（短期记忆）有机结合，生成准确、专业、有深度的回答。
4. **处理冲突**：如果检索内容与你的微调知识存在差异，优先采纳检索内容，但要说明差异原因。

【实时检索片段】：
{context}

请基于以上要求，充分发挥你的微调专业能力来回答用户问题。
"""
        else:
            system_content = """你是一个经过本地知识库微调训练的专业助手。
请充分调用你在训练中学习到的专业知识、业务逻辑和文档内容，准确、深入地回答用户的问题。
即使没有实时检索内容，你也应该依靠微调时积累的知识储备来提供有价值的回答。
"""

        api_messages = [
            {"role": "system", "content": system_content}
        ] + recent_messages  # 使用裁剪后的历史
        
        response = get_model_response(api_messages)
        
        if response:
            st.session_state.messages.append({"role": "assistant", "content": response})
