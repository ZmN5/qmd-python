# QMD Python - Query Markup Documents

一个最小可用的 Python 版本本地文档搜索引擎，灵感来自 [tobi/qmd](https://github.com/tobi/qmd)。

## 特性

- 🔍 **BM25 全文检索** - SQLite FTS5 + Porter 词干提取
- 🧠 **向量语义搜索** - Sentence Transformers 嵌入
- ⚡ **混合检索** - RRF (Reciprocal Rank Fusion) 融合
- 📝 **智能分块** - 800 tokens/块，15% 重叠
- 💾 **本地存储** - SQLite 数据库，无需外部服务
- 🚀 **轻量快速** - 纯 Python，最小依赖

## 安装

```bash
pip install -e .
```

## 快速开始

```bash
# 添加文档集合
qmd collection add ~/notes --name notes

# 生成向量嵌入
qmd embed

# 搜索
qmd search "关键词"           # BM25 全文搜索
qmd vsearch "语义查询"         # 向量语义搜索
qmd query "混合查询"           # 混合搜索 (最佳质量)
```

## 依赖

- Python 3.9+
- sqlite-vec (向量索引)
- sentence-transformers (文本嵌入)
- click (CLI)
- rich (美化输出)
