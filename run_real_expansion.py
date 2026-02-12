#!/usr/bin/env python3
"""
实际执行查询扩展，使用真实 LLM 模型
"""

import sys
import time
sys.path.insert(0, '/Users/heshi/.openclaw/workspace/qmd-python')

# 直接导入，避免依赖问题
import importlib.util
spec = importlib.util.spec_from_file_location('query_expansion', 'qmd_python/query_expansion.py')
query_expansion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query_expansion)

QueryExpander = query_expansion.QueryExpander


def main():
    print("=" * 70)
    print("🚀 实际执行查询扩展 (使用真实 LLM)")
    print("=" * 70)
    
    # 测试查询
    test_queries = [
        "authentication flow",
        "machine learning",
        "deployment guide"
    ]
    
    print(f"\n📋 配置:")
    print(f"   模型: Qwen/Qwen3-1.7B")
    print(f"   设备: 自动检测")
    print(f"   缓存: 启用")
    
    try:
        print(f"\n⏳ 初始化 QueryExpander...")
        start_time = time.time()
        
        expander = QueryExpander(
            model_name="Qwen/Qwen3-1.7B",
            use_cache=True
        )
        
        init_time = time.time() - start_time
        print(f"   ✓ 初始化完成 ({init_time:.2f}s)")
        print(f"   实际设备: {expander.device}")
        
        for query in test_queries:
            print(f"\n{'-' * 70}")
            print(f"🔍 查询: \"{query}\"")
            print(f"{'-' * 70}")
            
            start_time = time.time()
            
            try:
                result = expander.expand(query, num_variations=2)
                
                expand_time = time.time() - start_time
                print(f"\n   ⏱️  扩展耗时: {expand_time:.2f}s")
                print(f"\n   📤 扩展结果:")
                
                for i, eq in enumerate(result):
                    marker = "⭐" if eq.source == "original" else "  "
                    weight_str = f"(weight: {eq.weight}x)"
                    source_str = f"[{eq.source}]"
                    print(f"   {marker} [{i}] \"{eq.text}\"")
                    print(f"          {source_str} {weight_str}")
                
            except Exception as e:
                print(f"   ❌ 扩展失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 显示缓存统计
        print(f"\n{'=' * 70}")
        print("📊 缓存统计")
        print(f"{'=' * 70}")
        stats = expander.get_cache_stats()
        if stats:
            print(f"   总条目: {stats['total']}")
            print(f"   有效: {stats['valid']}")
            print(f"   过期: {stats['expired']}")
        
    except Exception as e:
        print(f"\n❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
