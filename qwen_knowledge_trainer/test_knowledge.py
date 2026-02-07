"""
知识测试模块
验证模型是否成功学习了文档知识
"""
import logging
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from .config import TEST_CONFIG, OUTPUT_DIR
from .inference_server import VLLMInferenceServer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KnowledgeTester:
    """知识测试器"""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        初始化测试器
        
        Args:
            model_path: 模型路径
        """
        self.inference_server = VLLMInferenceServer(model_path)
        self.test_results = []
        
    def create_test_questions(self, documents: Dict[str, str]) -> List[Dict]:
        """
        基于文档内容创建测试问题
        
        Args:
            documents: 文档字典 {文件名: 内容}
            
        Returns:
            测试问题列表
        """
        test_questions = []
        
        # 通用问题模板
        general_templates = [
            "请总结一下你学习的文档内容",
            "文档中提到了哪些关键概念？",
            "请列举文档中的重要信息",
        ]
        
        for template in general_templates:
            test_questions.append({
                "question": template,
                "type": "general",
                "source": "all",
            })
        
        # 针对每个文档的特定问题
        for file_name, content in documents.items():
            # 提取前 200 个字符作为上下文
            context_snippet = content[:200]
            
            specific_questions = [
                f"请总结文档《{file_name}》的主要内容",
                f"在文档《{file_name}》中，提到了什么？",
                f"根据文档《{file_name}》，解释相关概念",
            ]
            
            for q in specific_questions:
                test_questions.append({
                    "question": q,
                    "type": "specific",
                    "source": file_name,
                    "context": context_snippet,
                })
        
        return test_questions
    
    def run_test(self, questions: List[Dict]) -> List[Dict]:
        """
        运行测试
        
        Args:
            questions: 问题列表
            
        Returns:
            测试结果列表
        """
        logger.info(f"开始测试，共 {len(questions)} 个问题")
        
        results = []
        
        for idx, q_data in enumerate(questions, 1):
            question = q_data["question"]
            logger.info(f"\n[{idx}/{len(questions)}] 测试问题: {question}")
            
            try:
                # 查询模型
                answer = self.inference_server.query(
                    question=question,
                    system_prompt="你是一个专业的知识助手，请根据你学习的文档内容准确回答问题。"
                )
                
                logger.info(f"回答: {answer[:200]}...")
                
                result = {
                    "question": question,
                    "answer": answer,
                    "type": q_data.get("type", "unknown"),
                    "source": q_data.get("source", "unknown"),
                    "timestamp": datetime.now().isoformat(),
                    "status": "success"
                }
                
            except Exception as e:
                logger.error(f"测试失败: {e}")
                result = {
                    "question": question,
                    "answer": "",
                    "error": str(e),
                    "status": "failed"
                }
            
            results.append(result)
        
        logger.info("\n测试完成")
        return results
    
    def evaluate_answers(self, results: List[Dict], documents: Dict[str, str]) -> Dict:
        """
        评估答案质量
        
        Args:
            results: 测试结果
            documents: 原始文档
            
        Returns:
            评估报告
        """
        evaluation = {
            "total_questions": len(results),
            "successful_answers": 0,
            "failed_answers": 0,
            "average_answer_length": 0,
            "questions_with_document_keywords": 0,
        }
        
        # 从文档中提取关键词（简单实现）
        all_text = " ".join(documents.values())
        # 这里可以使用更复杂的关键词提取算法
        keywords = set()
        for word in all_text.split():
            if len(word) > 2:  # 简单过滤
                keywords.add(word)
        
        total_length = 0
        keyword_matches = 0
        
        for result in results:
            if result["status"] == "success":
                evaluation["successful_answers"] += 1
                answer = result["answer"]
                total_length += len(answer)
                
                # 检查答案中是否包含文档关键词
                answer_words = set(answer.split())
                if keywords & answer_words:  # 集合交集
                    keyword_matches += 1
            else:
                evaluation["failed_answers"] += 1
        
        if evaluation["successful_answers"] > 0:
            evaluation["average_answer_length"] = total_length / evaluation["successful_answers"]
            evaluation["questions_with_document_keywords"] = keyword_matches
            evaluation["keyword_coverage_rate"] = keyword_matches / evaluation["successful_answers"]
        
        return evaluation
    
    def save_results(self, results: List[Dict], evaluation: Dict, output_file: str = "test_results.json"):
        """
        保存测试结果
        
        Args:
            results: 测试结果
            evaluation: 评估报告
            output_file: 输出文件名
        """
        output_path = OUTPUT_DIR / output_file
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "evaluation": evaluation,
            "results": results,
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info(f"测试结果已保存到: {output_path}")
    
    def print_summary(self, evaluation: Dict):
        """打印测试摘要"""
        print("\n" + "="*60)
        print("测试摘要")
        print("="*60)
        print(f"总问题数: {evaluation['total_questions']}")
        print(f"成功回答: {evaluation['successful_answers']}")
        print(f"失败回答: {evaluation['failed_answers']}")
        print(f"平均答案长度: {evaluation.get('average_answer_length', 0):.1f} 字符")
        print(f"包含文档关键词的问题数: {evaluation.get('questions_with_document_keywords', 0)}")
        print(f"关键词覆盖率: {evaluation.get('keyword_coverage_rate', 0):.2%}")
        print("="*60)
    
    def run_full_test(self, documents: Dict[str, str], custom_questions: Optional[List[str]] = None):
        """
        运行完整的测试流程
        
        Args:
            documents: 文档字典
            custom_questions: 自定义问题列表（可选）
        """
        # 1. 创建测试问题
        if custom_questions:
            test_questions = [{"question": q, "type": "custom", "source": "user"} for q in custom_questions]
        else:
            test_questions = self.create_test_questions(documents)
        
        # 2. 运行测试
        results = self.run_test(test_questions)
        
        # 3. 评估结果
        evaluation = self.evaluate_answers(results, documents)
        
        # 4. 保存结果
        self.save_results(results, evaluation)
        
        # 5. 打印摘要
        self.print_summary(evaluation)
        
        return results, evaluation


def main():
    """测试脚本入口"""
    import sys
    from .document_parser import DocumentParser
    from .config import KNOWLEDGE_BASE_DIR
    
    # 解析命令行参数
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    # 1. 解析文档（用于生成测试问题和评估）
    parser = DocumentParser()
    documents = parser.parse_directory(KNOWLEDGE_BASE_DIR)
    
    if not documents:
        logger.warning("未找到文档，使用默认测试问题")
        documents = {"sample.txt": "这是一个示例文档"}
    
    # 2. 创建测试器
    tester = KnowledgeTester(model_path)
    
    # 3. 运行测试
    tester.run_full_test(documents)


if __name__ == "__main__":
    main()
