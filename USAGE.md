# QMD Python 使用指南

## 安装

```bash
cd qmd-python
pip install -e .
```

第一次运行时会自动下载 embedding 模型（约 100MB）。

## 快速开始

### 1. 添加文档集合

```bash
# 添加当前目录的 markdown 文件
qmd collection add ./sample_docs --name notes

# 添加自定义路径和模式
qmd collection add ~/Documents/notes --name mynotes --pattern "**/*.md"
```

### 2. 生成向量嵌入

```bash
# 为所有文档生成 embeddings
qmd embed

# 重新索引特定集合
qmd embed --collection notes
```

### 3. 搜索

```bash
# BM25 全文搜索 (最快)
qmd search "machine learning"

# 向量语义搜索
qmd vsearch "AI and neural networks"

# 混合搜索 (最佳质量)
qmd query "deep learning applications"
```

### 4. 查看状态

```bash
qmd status
```

### 5. 获取文档

```bash
qmd get notes/machine-learning.md
```

## Python API 使用

```python
from qmd_python import Store, EmbeddingModel, Indexer

# 初始化
store = Store()

# 添加集合并索引
store.add_collection("notes", "./docs")
store.index_collection("notes")

# 生成 embeddings
model = EmbeddingModel()
indexer = Indexer(store, model)
indexer.index_all()

# 搜索
results = store.hybrid_search("machine learning", model, limit=5)
for r in results:
    print(f"{r.score:.2f} - {r.document.title}")

store.close()
```

## 项目结构

```
qmd-python/
├── qmd_python/
│   ├── __init__.py      # 包入口
│   ├── store.py         # 核心存储和检索逻辑
│   ├── embeddings.py    # 向量嵌入模型
│   ├── indexer.py       # 文档索引器
│   └── cli.py           # 命令行接口
├── sample_docs/         # 示例文档
├── example.py           # 使用示例
├── requirements.txt
├── setup.py
└── README.md
```

## 技术细节

### 检索技术

| 技术 | 实现 | 用途 |
|-----|------|------|
| BM25 | SQLite FTS5 | 关键词匹配 |
| 向量搜索 | sqlite-vec + SentenceTransformers | 语义相似度 |
| RRF 融合 | Reciprocal Rank Fusion | 多路召回融合 |
| 分块 | 800 tokens/块，15%重叠 | 长文档处理 |

### 默认配置

- **Embedding 模型**: BAAI/bge-small-en-v1.5 (384维)
- **分块大小**: 800 tokens
- **重叠率**: 15%
- **RRF 参数**: k=60

## 与原版 QMD 的差异

| 特性 | 原版 QMD | Python 版 |
|-----|---------|----------|
| 语言 | TypeScript/Bun | Python |
| LLM | node-llama-cpp (本地) | sentence-transformers |
| 重排序 | Qwen3-Reranker | 暂无 (可用 CrossEncoder 扩展) |
| 查询扩展 | 微调模型 | 暂无 (可用 GPT 扩展) |
| MCP 支持 | ✅ | ❌ |

Python 版本保留了核心检索功能，是一个**最小可用实现**，适合学习和快速部署。
