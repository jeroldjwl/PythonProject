#!/usr/bin/env python
"""
主入口脚本 - Qwen 知识库训练系统
提供完整的训练流程：文档解析 -> 数据处理 -> 模型训练 -> 测试验证
"""
import argparse
import logging
import os
from pathlib import Path

# 设置环境变量，在导入 PyTorch 之前！
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"  # 异步启动，减少延迟

from qwen_knowledge_trainer.config import KNOWLEDGE_BASE_DIR, TRAINING_DATA_DIR, BASE_MODEL_NAME, FINAL_MODEL_DIR
from qwen_knowledge_trainer.document_parser import DocumentParser
from qwen_knowledge_trainer.data_processor import DataProcessor
from qwen_knowledge_trainer.trainer import QwenTrainer
from qwen_knowledge_trainer.inference_server import VLLMInferenceServer
from qwen_knowledge_trainer.test_knowledge import KnowledgeTester

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Qwen 知识库训练系统 - 本地文档继续预训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 运行完整流程（解析、训练、测试）
  python run_training.py --mode full --doc-dir ./knowledge_base
  
  # 仅解析文档
  python run_training.py --mode parse --doc-dir ./knowledge_base
  
  # 仅训练（需要先解析文档）
  python run_training.py --mode train --training-mode pretrain
  
  # 仅测试已训练的模型
  python run_training.py --mode test --model-path ./outputs/final_model
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['full', 'parse', 'train', 'test'],
        default='full',
        help='运行模式: full(完整流程), parse(仅解析), train(仅训练), test(仅测试)'
    )
    
    parser.add_argument(
        '--doc-dir',
        type=str,
        default=str(KNOWLEDGE_BASE_DIR),
        help='文档目录路径'
    )
    
    parser.add_argument(
        '--training-mode',
        type=str,
        choices=['pretrain', 'instruct'],
        default='pretrain',
        help='训练模式: pretrain(继续预训练), instruct(指令微调)'
    )
    
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='模型路径（用于测试）'
    )
    
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='跳过训练步骤（用于调试数据处理）'
    )
    
    return parser.parse_args()


def step_parse_documents(doc_dir: str):
    """步骤1: 解析文档"""
    logger.info("="*60)
    logger.info("步骤 1: 解析文档")
    logger.info("="*60)
    
    doc_path = Path(doc_dir)
    if not doc_path.exists():
        logger.error(f"文档目录不存在: {doc_dir}")
        logger.info(f"请将文档放入目录: {doc_dir}")
        return None
    
    parser = DocumentParser()
    documents = parser.parse_directory(doc_path)
    
    if not documents:
        logger.warning("未找到任何文档！")
        logger.info(f"请确保 {doc_dir} 目录中包含支持的文档格式 (PDF, DOCX, TXT, MD)")
        return None
    
    logger.info(f"成功解析 {len(documents)} 个文档")
    return documents


def step_process_data(documents: dict, training_mode: str):
    """步骤2: 处理数据"""
    logger.info("="*60)
    logger.info("步骤 2: 处理数据")
    logger.info("="*60)
    
    processor = DataProcessor()
    data_path = processor.process_documents(documents, training_mode)
    
    logger.info(f"训练数据已生成: {data_path}")
    return data_path


def step_train_model(data_path: str, training_mode: str):
    """步骤3: 训练模型"""
    logger.info("="*60)
    logger.info("步骤 3: 训练模型")
    logger.info("="*60)
    
    trainer = QwenTrainer(use_4bit=True)
    
    try:
        trainer.run_training_pipeline(data_path, mode=training_mode)
        logger.info("训练完成！")
        return True
    except Exception as e:
        logger.error(f"训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def step_merge_model(adapter_path: str, output_path: str = None):
    """步骤: 合并 LoRA 权重（如果需要）"""
    logger.info("="*60)
    logger.info("步骤: 检查并合并模型权重")
    logger.info("="*60)
    
    adapter_dir = Path(adapter_path)
    if not adapter_dir.exists():
        logger.error(f"模型目录不存在: {adapter_path}")
        return None
    
    # 检查是否已经是完整模型（是否有 config.json）
    if (adapter_dir / "config.json").exists():
        logger.info("检测到完整模型，无需合并。")
        return adapter_path
    
    # 如果只有 adapter_config.json，说明是 LoRA adapter，需要合并
    if (adapter_dir / "adapter_config.json").exists():
        logger.info("检测到 LoRA adapter，正在合并权重以供 vLLM 推理...")
        
        merged_output_dir = adapter_dir.parent / (adapter_dir.name + "_merged")
        if output_path:
            merged_output_dir = Path(output_path)
            
        server = VLLMInferenceServer()
        try:
            # 合并权重需要基础模型路径
            server.merge_lora_weights(
                base_model_path=BASE_MODEL_NAME,
                adapter_path=str(adapter_dir),
                output_path=str(merged_output_dir)
            )
            logger.info(f"权重合并完成，完整模型保存至: {merged_output_dir}")
            return str(merged_output_dir)
        except Exception as e:
            logger.error(f"权重合并失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    else:
        logger.error(f"目录 {adapter_path} 既没有 config.json 也没有 adapter_config.json，不是有效的模型。")
        return None


def step_test_model(documents: dict, model_path: str = None):
    """步骤4: 测试模型"""
    logger.info("="*60)
    logger.info("步骤 4: 测试模型")
    logger.info("="*60)
    
    tester = KnowledgeTester(model_path)
    
    try:
        results, evaluation = tester.run_full_test(documents)
        logger.info("测试完成！")
        return True
    except Exception as e:
        logger.error(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_full_pipeline(args):
    """运行完整流程"""
    logger.info("\n" + "="*60)
    logger.info("Qwen 知识库训练 system - 完整流程")
    logger.info("="*60 + "\n")
    
    # 步骤1: 解析文档
    documents = step_parse_documents(args.doc_dir)
    if documents is None:
        logger.error("文档解析失败，终止流程")
        return
    
    # 步骤2: 处理数据
    data_path = step_process_data(documents, args.training_mode)
    if data_path is None:
        logger.error("数据处理失败，终止流程")
        return
    
    # 步骤3: 训练模型（如果未跳过）
    model_to_test = args.model_path or str(FINAL_MODEL_DIR)
    if not args.skip_training:
        success = step_train_model(data_path, args.training_mode)
        if not success:
            logger.error("模型训练失败，终止流程")
            return
        
        # 训练完成后，尝试合并权重以便测试
        merged_path = step_merge_model(str(FINAL_MODEL_DIR))
        if merged_path:
            model_to_test = merged_path
    else:
        logger.info("已跳过训练步骤")
        # 即使跳过训练，也要检查是否需要合并现有 adapter
        merged_path = step_merge_model(model_to_test)
        if merged_path:
            model_to_test = merged_path
    
    # 步骤4: 测试模型
    if model_to_test:
        step_test_model(documents, model_to_test)
    else:
        logger.error("无法确定测试模型路径")
    
    logger.info("\n" + "="*60)
    logger.info("流程完成！")
    logger.info("="*60)


def main():
    """主函数"""
    args = parse_arguments()
    
    if args.mode == 'full':
        # 运行完整流程
        run_full_pipeline(args)
    
    elif args.mode == 'parse':
        # 仅解析文档
        documents = step_parse_documents(args.doc_dir)
        if documents:
            logger.info(f"解析完成，共 {len(documents)} 个文档")
    
    elif args.mode == 'train':
        # 仅训练
        # 首先需要解析文档和处理数据
        documents = step_parse_documents(args.doc_dir)
        if documents:
            data_path = step_process_data(documents, args.training_mode)
            if data_path:
                # 训练前清理旧的合并模型
                merged_path = FINAL_MODEL_DIR.parent / (FINAL_MODEL_DIR.name + "_merged")
                if merged_path.exists():
                    import shutil
                    logger.info(f"清理旧的合并模型: {merged_path}")
                    shutil.rmtree(merged_path)
                
                success = step_train_model(data_path, args.training_mode)
                if success:
                    # 训练完成后合并权重
                    step_merge_model(str(FINAL_MODEL_DIR))
    
    elif args.mode == 'test':
        # 仅测试
        documents = step_parse_documents(args.doc_dir)
        if documents:
            model_path = args.model_path or str(FINAL_MODEL_DIR)
            merged_path = step_merge_model(model_path)
            if merged_path:
                step_test_model(documents, merged_path)


if __name__ == "__main__":
    main()
