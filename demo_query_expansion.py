#!/usr/bin/env python3
"""
演示查询扩展功能
展示原始查询如何使用 LLM 扩展为多个变体
"""

import sys
sys.path.insert(0, '/Users/heshi/.openclaw/workspace/qmd-python')

# 直接导入，避免加载 store 的依赖
import importlib.util
spec = importlib.util.spec_from_file_location('query_expansion', 'qmd_python/query_expansion.py')
query_expansion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query_expansion)

QueryExpander = query_expansion.QueryExpander
LLMCache = query_expansion.LLMCache


def demo_llm_expander():
    """演示 QueryExpander 配置"""
    print("=" * 70)
    print("查询扩展示演 - LLM 策略")
    print("=" * 70)
    print("""
QueryExpander 使用本地 Qwen3 模型生成查询变体，与原始 QMD 实现一致。

原始 QMD 实现:
- 使用 node-llama-cpp 加载 Qwen3 GGUF 模型
- 本地运行，无需 API
- SQLite 缓存持久化

Python 实现:
- 使用 transformers 加载 Qwen3
- 本地运行，无需 API  
- SQLite 缓存持久化 (~/.cache/qmd-python/llm_cache.sqlite)
""")
    
    # 展示配置（不加载模型）
    print("📋 默认配置:")
    print(f"   模型: Qwen/Qwen3-1.7B")
    print(f"   设备: 自动检测 (CUDA > MPS > CPU)")
    print(f"   缓存: 启用 (~/.cache/qmd-python/llm_cache.sqlite)")
    print(f"   TTL:  24小时")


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
    3. "login process" (1x)      -> BM25 + Vector     [LLM 生成]
    4. "sign in workflow" (1x)   -> BM25 + Vector     [LLM 生成]
  
  RRF 融合所有结果 -> 重排序 -> 最终结果
""")


def demo_prompt_format():
    """演示 Prompt 格式"""
    print("\n" + "=" * 70)
    print("Prompt 格式（与原始 QMD 一致）")
    print("=" * 70)
    print("""
Prompt 模板:
--------------------------------------------------
Generate 2 alternative ways to search for the same information.
The alternatives should be semantically similar but use different 
words or phrasings.

Original query: "authentication flow"

Provide only the alternative queries, one per line, without 
numbering or quotes:
--------------------------------------------------

LLM 生成回复:
  login process
  sign in workflow

解析结果:
  ⭐ 0. authentication flow  [original]  (权重: 2.0x)
     1. login process        [llm]       (权重: 1.0x)
     2. sign in workflow     [llm]       (权重: 1.0x)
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


def demo_usage():
    """演示使用方法"""
    print("\n" + "=" * 70)
    print("使用方法")
    print("=" * 70)
    print("""
CLI 使用:
    # 启用查询扩展
    qmd query "authentication flow" --expand
    
    # 显示扩展后的查询
    qmd query "machine learning" --expand --show-expanded
    
    # 使用特定模型
    qmd query "deployment guide" --expand --expansion-model "Qwen/Qwen3-1.7B"
    
    # 禁用缓存
    qmd query "query" --expand --no-expansion-cache
    
    # 组合重排序
    qmd query "query" --expand --rerank

Python API 使用:
    from qmd_python.query_expansion import QueryExpander
    
    expander = QueryExpander()  # 默认使用 Qwen/Qwen3-1.7B
    result = expander.expand("your query", num_variations=2)
    
    for eq in result:
        print(f"{eq.text} (weight: {eq.weight}x)")

模型下载:
    - 首次使用自动从 HuggingFace 下载
    - 缓存位置: ~/.cache/huggingface/
    - Qwen3-1.7B 大小: ~3.4GB
""")


if __name__ == "__main__":
    demo_llm_expander()
    demo_weight_distribution()
    demo_prompt_format()
    demo_cache_mechanism()
    demo_usage()
    
    print("\n" + "=" * 70)
    print("演示完成！")
    print("=" * 70)
