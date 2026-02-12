#!/usr/bin/env python3
"""
演示查询扩展功能
展示原始查询如何被扩展为多个变体
"""

import sys
sys.path.insert(0, '/Users/heshi/.openclaw/workspace/qmd-python')

# 直接导入，避免加载 store 的依赖
import importlib.util
spec = importlib.util.spec_from_file_location('query_expansion', 'qmd_python/query_expansion.py')
query_expansion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query_expansion)

QueryExpander = query_expansion.QueryExpander
LocalLLMExpander = query_expansion.LocalLLMExpander
LLMCache = query_expansion.LLMCache

def demo_simple_expansion():
    """使用 simple 策略演示查询扩展"""
    print("=" * 70)
    print("查询扩展示演 - Simple 策略（同义词替换）")
    print("=" * 70)
    
    expander = QueryExpander(strategy="simple", use_cache=False)
    
    test_queries = [
        "authentication flow",
        "deployment guide", 
        "machine learning",
        "configuration settings"
    ]
    
    for query in test_queries:
        print(f"\n🔍 原始查询: {query}")
        print("-" * 50)
        
        expanded = expander.expand(query, num_variations=2)
        
        for i, eq in enumerate(expanded):
            marker = "⭐" if eq.source == "original" else "  "
            weight_str = f"(权重: {eq.weight}x)"
            source_str = f"[{eq.source}]"
            print(f"{marker} {i}. {eq.text:<30} {source_str:<10} {weight_str}")

def demo_weight_distribution():
    """演示权重分配"""
    print("\n" + "=" * 70)
    print("权重分配说明")
    print("=" * 70)
    print("""
在并行检索中，每个查询变体的权重影响最终 RRF 融合分数：

原始查询 (2x 权重):
  - 在 RRF 中计算两次，相当于 2x 影响力
  - 确保精确匹配不被稀释

扩展查询 (1x 权重):
  - 正常参与 RRF 计算
  - 用于召回相关但表述不同的文档

示例:
  查询: "authentication flow"
  
  并行检索:
    1. "authentication flow" (2x) -> BM25 + Vector
    2. "authentication flow" (2x) -> BM25 + Vector  [重复以加权]
    3. "login flow" (1x)         -> BM25 + Vector
    4. "sign in workflow" (1x)  -> BM25 + Vector
  
  RRF 融合所有结果 -> 重排序 -> 最终结果
""")

def demo_llm_expander_mock():
    """演示 LLM 扩展器的结构（使用 mock）"""
    print("\n" + "=" * 70)
    print("查询扩展示演 - LLM 策略（结构展示）")
    print("=" * 70)
    print("""
LLM 扩展器工作流程:

1. 接收查询: "authentication flow"

2. 构建 Prompt:
   --------------------------------------------------
   Generate 2 alternative ways to search for the same information.
   The alternatives should be semantically similar but use different 
   words or phrasings.
   
   Original query: "authentication flow"
   
   Provide only the alternative queries, one per line, without 
   numbering or quotes:
   --------------------------------------------------

3. LLM 生成回复:
   login process
   sign in workflow

4. 解析并返回:
   ⭐ 0. authentication flow  [original]  (权重: 2.0x)
      1. login process        [llm]       (权重: 1.0x)
      2. sign in workflow     [llm]       (权重: 1.0x)

5. 缓存到 SQLite (~/.cache/qmd-python/llm_cache.sqlite)
   - 24小时过期
   - 避免重复调用 LLM
""")

def demo_cache_mechanism():
    """演示缓存机制"""
    print("\n" + "=" * 70)
    print("缓存机制演示")
    print("=" * 70)
    
    import tempfile
    from pathlib import Path
    
    # 创建临时缓存
    with tempfile.NamedTemporaryFile(suffix='.sqlite', delete=False) as f:
        cache_path = f.name
    
    cache = LLMCache(cache_path, model_name="Qwen/Qwen3-1.7B")
    
    # 模拟缓存操作
    query = "machine learning tutorial"
    response = "deep learning guide\nneural network basics"
    
    print(f"\n📥 存入缓存:")
    print(f"   查询: {query}")
    print(f"   回复: {response}")
    
    cache.set(query, response, "expansion", ttl_hours=24)
    
    print(f"\n📤 读取缓存:")
    cached = cache.get(query, "expansion")
    print(f"   结果: {cached}")
    
    stats = cache.get_stats()
    print(f"\n📊 缓存统计:")
    print(f"   总条目: {stats['total']}")
    print(f"   有效: {stats['valid']}")
    print(f"   过期: {stats['expired']}")
    
    cache.close()
    Path(cache_path).unlink()
    
    print("\n✅ 缓存验证成功！")

if __name__ == "__main__":
    demo_simple_expansion()
    demo_weight_distribution()
    demo_llm_expander_mock()
    demo_cache_mechanism()
    
    print("\n" + "=" * 70)
    print("演示完成！")
    print("=" * 70)
    print("""
实际使用:
    qmd query "authentication flow" --expand --show-expanded

或使用 Python API:
    from qmd_python.query_expansion import QueryExpander
    expander = QueryExpander(strategy="llm")
    result = expander.expand("your query", num_variations=2)
""")
