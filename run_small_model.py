#!/usr/bin/env python3
"""
使用更小的模型执行查询扩展 (Qwen3-0.6B, ~1.2GB)
"""

import sys
import time
sys.path.insert(0, '/Users/heshi/.openclaw/workspace/qmd-python')

import warnings
warnings.filterwarnings("ignore")

import importlib.util
spec = importlib.util.spec_from_file_location('query_expansion', 'qmd_python/query_expansion.py')
query_expansion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query_expansion)

QueryExpander = query_expansion.QueryExpander


def main():
    print("=" * 70)
    print("🚀 查询扩展 - 使用轻量级模型 (Qwen3-0.6B)")
    print("=" * 70)
    
    # 使用 0.6B 模型（更小更快）
    model_name = "Qwen/Qwen3-0.6B"
    
    print(f"\n📋 配置:")
    print(f"   模型: {model_name} (~1.2GB，比 1.7B 快 3x)")
    print(f"   设备: 自动检测")
    print(f"   缓存: 启用")
    
    test_queries = [
        "authentication flow",
        "machine learning", 
        "deployment guide",
        "configuration settings",
        "API documentation"
    ]
    
    try:
        print(f"\n⏳ 初始化 QueryExpander...")
        print(f"   首次运行将下载模型 (~1.2GB)...")
        start_time = time.time()
        
        expander = QueryExpander(
            model_name=model_name,
            use_cache=True
        )
        
        init_time = time.time() - start_time
        print(f"   ✓ 初始化完成 ({init_time:.2f}s)")
        print(f"   设备: {expander.device}")
        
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
        
        # 显示缓存统计
        print(f"\n{'=' * 70}")
        print("📊 缓存统计")
        print(f"{'=' * 70}")
        stats = expander.get_cache_stats()
        if stats:
            print(f"   总条目: {stats['total']}")
            print(f"   有效: {stats['valid']}")
            print(f"   过期: {stats['expired']}")
        
        print(f"\n{'=' * 70}")
        print("✅ 所有查询扩展完成!")
        print(f"{'=' * 70}")
        print("""
💡 说明:
- 使用 Qwen3-0.6B 模型（约 1.2GB）
- 扩展结果已缓存到 SQLite
- 下次查询相同内容将直接读取缓存（< 10ms）
- 如需使用 1.7B 模型，修改 model_name 参数
""")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
