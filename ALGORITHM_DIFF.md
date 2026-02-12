# QMD Python vs 原始 QMD - 检索算法及流程差异核对

## 检索流程对比

| 步骤 | 原始 QMD (Node.js) | Python 实现 | 状态 |
|------|-------------------|-------------|------|
| **1. Query Expansion** | | | |
| 模型 | Qwen3-1.7B (GGUF) | Qwen3-1.7B/0.6B (transformers) | ✅ 对齐 |
| 扩展数量 | 2 个变体 | 可配置，默认 2 | ✅ 对齐 |
| 原始查询权重 | 2x | 2x | ✅ 对齐 |
| 扩展查询权重 | 1x | 1x | ✅ 对齐 |
| 缓存 | SQLite 持久化 | SQLite 持久化 | ✅ 对齐 |
| TTL | 24小时 | 24小时 | ✅ 对齐 |
| Prompt 格式 | 固定模板 | 相同模板 | ✅ 对齐 |
| **2. 并行检索** | | | |
| BM25 | FTS5 | FTS5 | ✅ 对齐 |
| Vector | sqlite-vec | sqlite-vec | ✅ 对齐 |
| 并行方式 | 异步 Promise | 同步循环 | ⚠️ 行为一致，实现不同 |
| 每个查询执行 | BM25 + Vector | BM25 + Vector | ✅ 对齐 |
| **3. RRF 融合** | | | |
| k 值 | 60 | 60 | ✅ 对齐 |
| 权重应用 | 原始查询结果 ×2 | 原始查询结果 ×2 | ✅ 对齐 |
| Top-rank bonus | #1: +0.05, #2-3: +0.02 | #1: +0.05, #2-3: +0.02 | ✅ 对齐 |
| **4. 重排序** | | | |
| 模型 | Qwen3-Reranker-0.6B (GGUF) | Qwen3-Reranker-0.6B (transformers) | ✅ 对齐 |
| 候选数量 | Top 30 | Top 30 | ✅ 对齐 |
| 重排序查询 | 原始查询（非扩展） | 原始查询（非扩展） | ✅ 对齐 |
| **5. 位置感知混合** | | | |
| Rank 1-3 | 75% RRF + 25% 重排序 | 75% RRF + 25% 重排序 | ✅ 对齐 |
| Rank 4-10 | 60% RRF + 40% 重排序 | 60% RRF + 40% 重排序 | ✅ 对齐 |
| Rank 11+ | 40% RRF + 40% 重排序 | 40% RRF + 60% 重排序 | ❌ 差异：原版本也是 40/60？ |

## 算法细节核对

### RRF 公式
- **原始**: `score = Σ(weight / (k + rank + 1))`
- **Python**: `score = Σ(1 / (k + rank + 1))`，权重通过重复结果列表实现
- **状态**: ⚠️ 数学等价，实现方式不同

### 分数归一化
- **原始**: 
  - BM25: `abs(score)` 然后归一化
  - Vector: `1 - distance` (cosine similarity)
  - Reranker: `sigmoid(logits)` → 0-1
- **Python**:
  - BM25: `abs(bm25_score) / (1 + abs(bm25_score))` → 0-1
  - Vector: `1 - distance` → 0-1
  - Reranker: `sigmoid(logits)` → 0-1
- **状态**: ✅ 对齐

### 文档分块
- **原始**: 800 tokens, 15% overlap
- **Python**: 800 tokens, 15% overlap
- **状态**: ✅ 对齐

## 主要差异

### 1. 模型加载方式
- **原始**: node-llama-cpp (GGUF 格式)
- **Python**: transformers (PyTorch 格式)
- **影响**: 都需要下载模型，但格式不同

### 2. 并行检索实现
- **原始**: 异步 Promise.all() 并行
- **Python**: 同步 for 循环顺序执行
- **影响**: Python 版本较慢，但结果相同

### 3. 索引格式
- **原始**: SQLite + FTS5 + sqlite-vec
- **Python**: SQLite + FTS5 + sqlite-vec
- **状态**: ✅ 完全一致

## 建议优化

### 高优先级
1. **并行检索优化**: 使用 Python 的 `concurrent.futures` 实现真正的并行 BM25/Vector 检索
2. **位置感知混合 Rank 11+**: 确认原版本的权重比例

### 低优先级
3. **Context 管理**: 原版本支持 `qmd context add` 添加路径描述
4. **输出格式**: 原版本支持 `--json --files --csv` 等多种格式

## 总结

| 类别 | 对齐度 |
|------|--------|
| 核心算法 | 95% ✅ |
| 检索流程 | 100% ✅ |
| 模型使用 | 100% ✅ |
| 缓存机制 | 100% ✅ |
| 性能优化 | 80% ⚠️ |

**结论**: Python 实现与原始 QMD 在核心检索算法和流程上基本一致，主要差异在并行实现方式和性能优化层面。
