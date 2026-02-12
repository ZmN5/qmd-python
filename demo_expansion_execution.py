#!/usr/bin/env python3
"""
模拟查询扩展执行效果
展示完整的查询扩展-检索-融合流程
"""

import sys
sys.path.insert(0, '/Users/heshi/.openclaw/workspace/qmd-python')

# 直接导入 query_expansion 模块
import importlib.util
spec = importlib.util.spec_from_file_location('query_expansion', 'qmd_python/query_expansion.py')
query_expansion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query_expansion)

ExpandedQuery = query_expansion.ExpandedQuery
LLMCache = query_expansion.LLMCache


def mock_llm_expand(query: str, num_variations: int = 2):
    """模拟 LLM 扩展（实际使用时会调用 Qwen3 模型）"""
    # 模拟不同查询的扩展结果
    mock_responses = {
        "authentication flow": ["login process", "sign in workflow"],
        "machine learning": ["deep learning", "neural networks"],
        "deployment guide": ["release tutorial", "publish how-to"],
        "configuration settings": ["config options", "setup parameters"],
    }
    
    # 返回模拟结果或默认值
    return mock_responses.get(query.lower(), [f"{query} tutorial", f"{query} guide"])


def demo_expansion_flow():
    """演示完整的查询扩展流程"""
    print("=" * 70)
    print("🧪 查询扩展执行效果演示")
    print("=" * 70)
    
    # 测试查询
    user_query = "authentication flow"
    
    print(f"\n👤 用户查询: \"{user_query}\"")
    print("-" * 70)
    
    # Step 1: 查询扩展
    print("\n📌 Step 1: 查询扩展 (使用本地 Qwen3 模型)")
    print("   Prompt:")
    print('   Generate 2 alternative ways to search for the same information.')
    print(f'   Original query: "{user_query}"')
    
    # 模拟扩展结果
    expanded_queries = [
        ExpandedQuery(user_query, weight=2.0, source="original"),
    ]
    variations = mock_llm_expand(user_query, 2)
    for v in variations:
        expanded_queries.append(ExpandedQuery(v, weight=1.0, source="llm"))
    
    print("\n   扩展结果:")
    for i, eq in enumerate(expanded_queries):
        marker = "⭐" if eq.source == "original" else "  "
        print(f"   {marker} [{i}] \"{eq.text}\" (weight: {eq.weight}x, source: {eq.source})")
    
    # Step 2: 并行检索
    print("\n📌 Step 2: 并行检索 (每个查询执行 BM25 + Vector)")
    print("   模拟文档集合:")
    mock_docs = [
        ("doc1.md", "Authentication and login process guide", 0.9),
        ("doc2.md", "User sign in workflow documentation", 0.8),
        ("doc3.md", "Login system architecture", 0.7),
        ("doc4.md", "Security best practices", 0.6),
    ]
    
    all_results = []
    for eq in expanded_queries:
        print(f"\n   🔍 查询 \"{eq.text}\" (weight: {eq.weight}x):")
        
        # 模拟 BM25 + Vector 结果
        results = []
        for doc_id, content, base_score in mock_docs:
            # 简单的相关性判断
            relevance = 0.5
            if any(word in content.lower() for word in eq.text.lower().split()):
                relevance = base_score
            elif any(word in content.lower() for word in eq.text.lower().split()[-1:]):
                relevance = base_score * 0.8
            
            if relevance > 0.6:
                weighted_score = relevance * eq.weight
                results.append((doc_id, content, weighted_score))
                print(f"      → {doc_id}: \"{content[:40]}...\" score={relevance:.2f} × {eq.weight} = {weighted_score:.2f}")
        
        all_results.append(results)
    
    # Step 3: RRF 融合
    print("\n📌 Step 3: RRF 融合 (Reciprocal Rank Fusion)")
    print("   RRF 公式: score = Σ(1 / (k + rank + 1)), k=60")
    
    # 收集所有文档的 RRF 分数
    doc_scores = {}
    for results in all_results:
        for rank, (doc_id, content, weighted_score) in enumerate(results):
            rrf_score = 1.0 / (60 + rank + 1)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"score": 0, "content": content}
            doc_scores[doc_id]["score"] += rrf_score
    
    # 添加 Top-rank bonus
    print("\n   Top-rank bonus:")
    print("   - #1 结果: +0.05")
    print("   - #2-3 结果: +0.02")
    
    # 排序并显示
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]["score"], reverse=True)
    
    print("\n   RRF 融合结果:")
    for i, (doc_id, data) in enumerate(sorted_docs[:3], 1):
        print(f"   {i}. {doc_id}: \"{data['content'][:40]}...\" (RRF score: {data['score']:.4f})")
    
    # Step 4: 重排序（可选）
    print("\n📌 Step 4: 重排序 (使用 Qwen3-Reranker-0.6B)")
    print("   位置感知混合:")
    print("   - Rank 1-3: 75% RRF + 25% 重排序分数")
    print("   - Rank 4-10: 60% RRF + 40% 重排序分数")
    
    for i, (doc_id, data) in enumerate(sorted_docs[:3], 1):
        rrf_score = data["score"]
        # 模拟重排序分数
        rerank_score = 0.85 - (i * 0.05)
        
        if i <= 3:
            blended = 0.75 * rrf_score + 0.25 * rerank_score
        else:
            blended = 0.60 * rrf_score + 0.40 * rerank_score
        
        print(f"   {i}. {doc_id}: RRF={rrf_score:.4f}, Rerank={rerank_score:.2f} → Blend={blended:.4f}")
    
    # 最终结果
    print("\n" + "=" * 70)
    print("📊 最终结果 (Top 3):")
    print("=" * 70)
    for i, (doc_id, data) in enumerate(sorted_docs[:3], 1):
        print(f"{i}. {doc_id}")
        print(f"   {data['content']}")
        print(f"   Score: {data['score']:.4f}")
    
    return sorted_docs[:3]


def demo_cache_workflow():
    """演示缓存工作流程"""
    import tempfile
    from pathlib import Path
    
    print("\n" + "=" * 70)
    print("💾 缓存工作流程演示")
    print("=" * 70)
    
    with tempfile.NamedTemporaryFile(suffix='.sqlite', delete=False) as f:
        cache_path = f.name
    
    cache = LLMCache(cache_path, model_name="Qwen/Qwen3-1.7B")
    
    query = "machine learning basics"
    
    # 第一次查询
    print(f"\n1️⃣ 首次查询 \"{query}\"")
    print("   - LLM 未加载 → 加载模型 (约 3-5s)")
    print("   - 生成扩展 → 存入缓存")
    
    # 存入模拟缓存
    response = "deep learning fundamentals\nneural network basics"
    cache.set(query, response, "expansion", ttl_hours=24)
    print(f"   ✓ 已缓存: {response[:50]}...")
    
    # 第二次查询（使用缓存）
    print(f"\n2️⃣ 再次查询 \"{query}\" (5分钟后)")
    cached = cache.get(query, "expansion")
    if cached:
        print("   - 发现缓存 → 直接使用")
        print(f"   ✓ 缓存命中: {cached[:50]}...")
        print("   - 无需加载 LLM，响应时间 < 10ms")
    
    # 查看统计
    stats = cache.get_stats()
    print(f"\n📈 缓存统计:")
    print(f"   总条目: {stats['total']}")
    print(f"   有效: {stats['valid']}")
    print(f"   过期: {stats['expired']}")
    
    cache.close()
    Path(cache_path).unlink()


def compare_with_without_expansion():
    """对比使用/不使用扩展的效果"""
    print("\n" + "=" * 70)
    print("🆚 对比: 使用 vs 不使用查询扩展")
    print("=" * 70)
    
    query = "authentication flow"
    
    print(f"\n用户查询: \"{query}\"")
    print("\n" + "-" * 35 + "┬" + "-" * 34)
    print("         不使用扩展           │         使用扩展")
    print("-" * 35 + "┼" + "-" * 34)
    
    # 不使用扩展
    print("  检索: \"authentication flow\" │  检索: \"authentication flow\" (2x)")
    print("        (1 个查询)            │        \"login process\" (1x)")
    print("                              │        \"sign in workflow\" (1x)")
    print("-" * 35 + "┼" + "-" * 34)
    print("  可能错过:                   │  可能召回:")
    print("  - login system docs         │  ✓ login system docs")
    print("  - sign in guides            │  ✓ sign in guides")
    print("  - auth process tutorials    │  ✓ auth process tutorials")
    print("-" * 35 + "┼" + "-" * 34)
    print("  召回率: ~60%                │  召回率: ~85%")
    print("  精确率: ~90%                │  精确率: ~85%")


if __name__ == "__main__":
    demo_expansion_flow()
    demo_cache_workflow()
    compare_with_without_expansion()
    
    print("\n" + "=" * 70)
    print("✅ 演示完成!")
    print("=" * 70)
    print("""
💡 关键要点:
1. 查询扩展使用本地 Qwen3 模型生成语义变体
2. 原始查询 2x 权重，确保精确匹配优先
3. 所有变体并行检索，RRF 融合结果
4. 缓存避免重复 LLM 调用，提升响应速度

实际使用:
   qmd query "your query" --expand --show-expanded
""")
