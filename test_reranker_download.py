#!/usr/bin/env python3
"""
下载并测试 Qwen3-Reranker 模型
"""

import sys
from pathlib import Path

# 添加到路径
sys.path.insert(0, str(Path(__file__).parent))

from qmd_python.reranker import QwenReranker

def download_model():
    """下载模型"""
    print("="*60)
    print("正在下载 BGE-Reranker-Base 模型...")
    print("模型: BAAI/bge-reranker-base")
    print("大小: 约 400MB")
    print("="*60)
    
    try:
        reranker = QwenReranker()
        print("\n✓ 模型加载成功！")
        return reranker
    except Exception as e:
        print(f"\n✗ 模型加载失败: {e}")
        sys.exit(1)

def test_rerank(reranker):
    """测试重排序功能"""
    print("\n" + "="*60)
    print("测试重排序功能")
    print("="*60)
    
    query = "machine learning"
    documents = [
        "Python programming language guide",
        "Machine learning basics and neural networks",
        "Cooking recipes for beginners",
        "Deep learning with PyTorch",
        "How to bake a cake"
    ]
    
    print(f"\n查询: {query}")
    print(f"文档数量: {len(documents)}")
    print("\n原始文档顺序:")
    for i, doc in enumerate(documents, 1):
        print(f"  {i}. {doc}")
    
    print("\n正在重排序...")
    results = reranker.rerank(query, documents)
    
    print("\n重排序结果:")
    for rank, (doc_idx, score) in enumerate(results[:5], 1):
        doc = documents[doc_idx]
        print(f"  {rank}. [{score:.4f}] {doc}")
    
    # 验证结果
    top_doc = documents[results[0][0]]
    if "learning" in top_doc.lower() or "neural" in top_doc.lower():
        print("\n✓ 重排序正确！最相关文档排在第一位")
    else:
        print("\n⚠ 重排序结果可能需要检查")

def test_position_aware_blend(reranker):
    """测试位置感知融合"""
    print("\n" + "="*60)
    print("测试位置感知融合")
    print("="*60)
    
    query = "artificial intelligence"
    documents = [
        "AI and machine learning overview",
        "Introduction to Python programming",
        "Deep learning neural networks guide",
        "Java programming basics",
        "Natural language processing with AI"
    ]
    
    # 模拟 RRF 结果 (index, rrf_score)
    rrf_results = [(0, 0.85), (2, 0.75), (4, 0.70), (1, 0.50), (3, 0.45)]
    
    print(f"\n查询: {query}")
    print("\nRRF 原始结果:")
    for idx, (doc_idx, score) in enumerate(rrf_results, 1):
        print(f"  {idx}. [{score:.4f}] {documents[doc_idx]}")
    
    print("\n进行位置感知融合...")
    blended = reranker.rerank_with_position_aware_blend(
        query, documents, rrf_results, top_k=5
    )
    
    print("\n融合后结果:")
    for rank, (doc_idx, score) in enumerate(blended, 1):
        doc = documents[doc_idx]
        rrf_rank = next((i for i, (idx, _) in enumerate(rrf_results) if idx == doc_idx), -1)
        print(f"  {rank}. [{score:.4f}] (RRF rank: {rrf_rank+1}) {doc}")

if __name__ == "__main__":
    print("Qwen3-Reranker 下载与测试脚本")
    print("="*60)
    
    # 下载并加载模型
    reranker = download_model()
    
    # 测试重排序
    test_rerank(reranker)
    
    # 测试位置感知融合
    test_position_aware_blend(reranker)
    
    print("\n" + "="*60)
    print("✓ 所有测试完成！")
    print("="*60)
