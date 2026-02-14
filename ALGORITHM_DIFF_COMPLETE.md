# QMD-Python vs QMD-Node 实现差异对比报告

## 1. 架构和运行时差异

| 维度 | QMD-Node (原始版本) | QMD-Python |
|------|-------------------|------------|
| **运行时** | Bun (JavaScript/TypeScript) | Python 3.11+ |
| **数据库** | SQLite + sqlite-vec | SQLite + sqlite-vec |
| **LLM后端** | node-llama-cpp (GGUF模型) | transformers (HuggingFace) |
| **并发模型** | 单线程 + 异步Promise | 同步为主 + 可选并发 |
| **包管理** | package.json + bun.lock | pyproject.toml + uv.lock |

---

## 2. 嵌入模型实现差异

### Node 版本 (llm.ts)

```typescript
// 使用 node-llama-cpp 加载 GGUF 模型
const DEFAULT_EMBED_MODEL = "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";

async embed(text: string, options: EmbedOptions = {}): Promise<EmbeddingResult | null> {
  const context = await this.ensureEmbedContext();
  const embedding = await context.getEmbeddingFor(text);
  return {
    embedding: Array.from(embedding.vector),
    model: this.embedModelUri,
  };
}
```

**特点：**
- 支持直接从 HuggingFace 下载 GGUF 格式模型
- 使用 `node-llama-cpp` 的 EmbeddingContext
- 模型自动缓存到 `~/.cache/qmd/models`
- 支持空闲超时自动卸载 (5分钟)

### Python 版本 (embeddings.py)

```python
class EmbeddingModel:
    DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
    
    def __init__(self, model_name: Optional[str] = None):
        self.model = SentenceTransformer(self.model_name)
        self.dimensions = self.model.get_sentence_embedding_dimension()
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        # BGE模型使用查询前缀
        if len(texts) == 1 and len(texts[0]) < 200:
            texts = [f"Represent this sentence for searching relevant passages: {texts[0]}"]
        return self.model.encode(texts, normalize_embeddings=True)
```

**特点：**
- 使用 `sentence-transformers` 库
- 默认使用 BAAI/bge-small-en-v1.5 (384维)
- 对短查询自动添加 BGE 推荐前缀
- 模型在初始化时加载，无自动卸载机制

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 模型格式 | GGUF (量化) | HuggingFace Transformers |
| 默认模型 | embeddinggemma-300M | bge-small-en-v1.5 |
| 维度 | 384 | 384 |
| 内存管理 | 空闲自动卸载 | 常驻内存 |
| 批量处理 | Promise.all 并行 | 内置batch支持 |

---

## 3. 查询扩展实现差异

### Node 版本

```typescript
async expandQuery(query: string, options: { context?: string, includeLexical?: boolean } = {}): Promise<Queryable[]> {
  const grammar = await llama.createGrammar({
    grammar: `
      root ::= line+
      line ::= type ": " content "\\n"
      type ::= "lex" | "vec" | "hyde"
      content ::= [^\\n]+
    `
  });
  
  const prompt = `/no_think Expand this search query: ${query}`;
  const result = await session.prompt(prompt, {
    grammar,
    maxTokens: 600,
    temperature: 0.7,
    topK: 20,
    topP: 0.8,
  });
  
  // 返回结构化查询类型: lex (关键词), vec (语义), hyde (假设文档)
  return [{ type: 'lex' | 'vec' | 'hyde', text: ... }];
}
```

**特点：**
- 使用 GGUF 格式的本地模型 (`qmd-query-expansion-1.7B-gguf`)
- 通过 Grammar 约束输出格式，确保结构化输出
- 支持三种查询类型：lexical (BM25)、vector (语义)、hyde (假设文档)
- 使用 `/no_think` 前缀禁用思考模式

### Python 版本

```python
class QueryExpander:
    DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
    
    def _build_prompt(self, query: str, num_variations: int) -> str:
        return f"""Generate {num_variations} alternative ways to search for the same information.
The alternatives should be semantically similar but use different words or phrasings.

Original query: "{query}"

Provide only the alternative queries, one per line, without numbering or quotes:"""
    
    def expand(self, query: str, num_variations: int = 2) -> list[ExpandedQuery]:
        result = [ExpandedQuery(query, weight=2.0, source="original")]
        # 使用 transformers 生成变体
        variations = self._parse_response(self._generate(prompt), query, num_variations)
        result.extend(variations)
        return result
```

**特点：**
- 使用 transformers 加载 Qwen3-1.7B
- 无 Grammar 约束，依赖 prompt 工程
- 只生成文本变体，无查询类型分类
- 原始查询权重为 2.0，扩展查询权重为 1.0
- 支持内存缓存 + SQLite 持久化缓存

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 模型 | 专用GGUF (qmd-query-expansion-1.7B) | Qwen3-1.7B |
| 输出格式 | Grammar约束结构化 | 自由文本+解析 |
| 查询类型 | lex/vec/hyde分类 | 无分类，仅文本变体 |
| 缓存 | 数据库表 | SQLite独立文件 |
| 权重策略 | 无显式权重 | 原始2x，扩展1x |

---

## 4. 存储层实现差异

### 数据库 Schema

两者 Schema 基本一致：
- `content` - 内容可寻址存储 (hash → doc)
- `documents` - 文档元数据 (collection, path, title, hash)
- `documents_fts` - FTS5 全文搜索
- `content_vectors` - 向量元数据
- `vectors_vec` - sqlite-vec 虚拟表

### Node 版本特有功能

1. **虚拟路径系统**
```typescript
// qmd://collection/path 格式
export type VirtualPath = { collectionName: string; path: string };
export function parseVirtualPath(virtualPath: string): VirtualPath | null;
export function buildVirtualPath(collectionName: string, path: string): string;
```

2. **Collections YAML 配置**
```typescript
// ~/.config/qmd/index.yml
export type NamedCollection = {
  name: string;
  path: string;
  pattern: string;
  update?: string;  // 自定义更新命令
};
```

3. **上下文继承系统**
```typescript
// 支持层级上下文继承
export function getContextForPath(db: Database, collectionName: string, path: string): string | null;
```

### Python 版本简化

```python
class Store:
    def __init__(self, db_path: Optional[str] = None):
        self.db = sqlite3.connect(db_path or str(Path.home() / ".cache" / "qmd-python" / "index.sqlite"))
        # 无虚拟路径系统
        # Collections存储在数据库表中，非YAML
```

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 虚拟路径 | qmd:// 格式完整支持 | 无 |
| Collection配置 | YAML文件 | 数据库表 |
| 上下文继承 | 完整层级继承 | 基础实现 |
| 路径处理 | 支持Windows/Git Bash | Unix为主 |

---

## 5. 索引器实现差异

### Node 版本 (qmd.ts)

```typescript
async function indexFiles(pwd?: string, globPattern: string = DEFAULT_GLOB, collectionName?: string): Promise<void> {
  // 使用 Bun.Glob 扫描文件
  const glob = new Glob(globPattern);
  for await (const file of glob.scan({ cwd: resolvedPwd, onlyFiles: true })) {
    // 排除 node_modules, .git 等
    const shouldSkip = parts.some(part =>
      part === "node_modules" || part.startsWith(".") || excludeDirs.includes(part)
    );
    
    // 使用 handelize 规范化路径
    const path = handelize(relativeFile);
    
    // 检查重复hash，内容可寻址
    const existing = findActiveDocument(db, collectionName, path);
    if (existing?.hash === hash) {
      unchanged++;
    } else {
      // 插入或更新
    }
  }
}
```

### Python 版本 (indexer.py)

```python
class Indexer:
    def __init__(self, store: Store, model: Optional[EmbeddingModel] = None):
        self.store = store
        self.model = model or EmbeddingModel()
    
    def get_pending_hashes(self) -> list:
        # 查询需要嵌入的hash
        cursor = self.store.db.execute("""
            SELECT DISTINCT d.hash, c.doc
            FROM documents d
            JOIN content c ON c.hash = d.hash
            LEFT JOIN content_vectors v ON d.hash = v.hash AND v.seq = 0
            WHERE d.active = 1 AND v.hash IS NULL
        """)
        return cursor.fetchall()
    
    def embed_document(self, content_hash: str, content: str) -> int:
        # 分块 → 格式化 → 编码 → 存储
        chunks = self.store.chunk_document(content)
        texts = [f"title: none | text: {chunk['text'][:500]}" for chunk in chunks]
        embeddings = self.model.encode_documents(texts)
        # 存储到 vectors_vec
```

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 文件扫描 | Bun.Glob (异步) | pathlib.Path.glob (同步) |
| 路径规范化 | handelize (完整) | 相对路径 |
| 分块 | 按token数 (准确) | 按字符数 (估算) |
| 批量嵌入 | 支持 | 支持 |
| 进度显示 | OSC 9;4 终端进度条 | rich.progress |

---

## 6. LLM 管理和会话机制

### Node 版本 (llm.ts)

```typescript
class LLMSessionManager {
  private _activeSessionCount = 0;
  private _inFlightOperations = 0;
  
  canUnload(): boolean {
    return this._activeSessionCount === 0 && this._inFlightOperations === 0;
  }
  
  acquire(): void { this._activeSessionCount++; }
  release(): void { this._activeSessionCount--; }
}

class LlamaCpp {
  private inactivityTimer: ReturnType<typeof setTimeout> | null = null;
  private inactivityTimeoutMs = 5 * 60 * 1000; // 5分钟
  
  private touchActivity(): void {
    if (this.inactivityTimer) clearTimeout(this.inactivityTimer);
    this.inactivityTimer = setTimeout(() => {
      if (canUnloadLLM()) this.unloadIdleResources();
    }, this.inactivityTimeoutMs);
  }
}
```

**特点：**
- 引用计数管理活跃会话
- 空闲5分钟后自动卸载资源
- 可配置是否卸载模型 (默认只卸载context)
- 防止并发加载的 Promise guard

### Python 版本

```python
class QueryExpander:
    def __init__(self, ...):
        self._tokenizer = None
        self._model = None
        self._is_loaded = False
        self._memory_cache: dict[str, list[ExpandedQuery]] = {}
    
    def _load_model(self):
        """Lazy load model and tokenizer"""
        if self._is_loaded:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self._is_loaded = True
```

**特点：**
- 简单的懒加载机制
- 无自动卸载
- 内存缓存 + SQLite持久缓存
- 无并发控制

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 会话管理 | 引用计数+自动释放 | 无 |
| 空闲卸载 | 5分钟自动卸载 | 无 |
| 并发控制 | Promise guard | 无 |
| 缓存策略 | 数据库表 | 内存+SQLite |

---

## 7. 分块策略差异

### Node 版本

```typescript
// 字符分块 (同步)
export function chunkDocument(
  content: string, 
  maxChars: number = CHUNK_SIZE_CHARS,      // 3200
  overlapChars: number = CHUNK_OVERLAP_CHARS // 480
): { text: string; pos: number }[]

// Token分块 (异步，更准确)
export async function chunkDocumentByTokens(
  content: string,
  maxTokens: number = CHUNK_SIZE_TOKENS,      // 800
  overlapTokens: number = CHUNK_OVERLAP_TOKENS // 120
): Promise<{ text: string; pos: number; tokens: number }[]>
```

**智能断点优先级：**
1. 段落 (\n\n)
2. 句子 (. , ? , !)
3. 行 (\n)
4. 空格

### Python 版本

```python
def chunk_document(
    self, content: str, 
    max_chars: int = 3200,  # 800 tokens * 4 chars/token
    overlap_chars: int = 480  # 120 tokens * 4
) -> List[Dict[str, Any]]:
    # 相同优先级，但只有字符分块
```

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 分块方式 | Token分块 + 字符分块 | 仅字符分块 |
| 准确度 | 高 (真实token数) | 估算 (4字符/token) |
| 异步支持 | 是 | 否 |

---

## 8. 缓存机制差异

### Node 版本

```typescript
// 统一的数据库缓存表
export function setCachedResult(db: Database, cacheKey: string, result: string): void {
  db.prepare(`INSERT OR REPLACE INTO llm_cache (hash, result, created_at) VALUES (?, ?, ?)`)
    .run(cacheKey, result, now);
  // 自动清理：保留最近1000条
  if (Math.random() < 0.01) {
    db.exec(`DELETE FROM llm_cache WHERE hash NOT IN (SELECT hash FROM llm_cache ORDER BY created_at DESC LIMIT 1000)`);
  }
}
```

### Python 版本

```python
class LLMCache:
    """独立的SQLite缓存，支持TTL"""
    
    def set(self, query: str, response: str, cache_type: str = "expansion", ttl_hours: int | None = None):
        if ttl_hours:
            expires_at = (datetime.now() + timedelta(hours=ttl_hours)).isoformat()
        # 存储到独立数据库
```

### 关键差异

| 特性 | Node | Python |
|------|------|--------|
| 存储位置 | 主数据库 | 独立SQLite文件 |
| TTL支持 | 无 | 有 (小时级) |
| 自动清理 | 随机采样清理 | 可清理过期项 |
| 缓存类型 | 统一 | 支持多类型 (expansion/rerank) |

---

## 9. 重排序 (Rerank) 实现

### Node 版本

```typescript
async rerank(query: string, documents: RerankDocument[]): Promise<RerankResult> {
  const context = await this.ensureRerankContext();
  const ranked = await context.rankAndSort(query, texts);
  return {
    results: ranked.map(item => ({
      file: textToDoc.get(item.document)!.file,
      score: item.score,
      index: textToDoc.get(item.document)!.index,
    })),
    model: this.rerankModelUri,
  };
}
```

**使用专门的 reranker 模型：** `qwen3-reranker-0.6b-q8_0`

### Python 版本

```python
class Reranker:
    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    def rerank(self, query: str, documents: List[str]) -> List[Tuple[int, float]]:
        pairs = [(query, doc) for doc in documents]
        scores = self.model.predict(pairs, show_progress_bar=False)
        # 归一化到0-1
        min_score, max_score = min(scores), max(scores)
        if max_score > min_score:
            normalized = [(s - min_score) / (max_score - min_score) for s in scores]
        return sorted(enumerate(normalized), key=lambda x: x[1], reverse=True)
```

**使用 cross-encoder 模型**

---

## 10. 总结

### Node 版本优势
1. **更完善的架构**：虚拟路径、YAML配置、层级上下文
2. **更精准的LLM管理**：空闲卸载、会话引用计数
3. **更准确的分块**：基于真实token数
4. **结构化查询扩展**：Grammar约束输出

### Python 版本优势
1. **更简洁的代码**：更少的抽象层
2. **更成熟的生态**：sentence-transformers, transformers
3. **更灵活的缓存**：TTL支持
4. **更易于扩展**：Python ML生态

### 适用场景
- **Node版本**：生产环境，需要完整功能和精细控制
- **Python版本**：快速原型，算法实验，Python生态集成
