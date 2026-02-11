# Pytest BDD 测试示例

## 安装测试依赖

```bash
pip install -r requirements-dev.txt
```

## 运行测试

```bash
# 运行所有测试
pytest

# 运行特定 feature
pytest tests/test_collections.py

# 显示详细的 BDD 场景
pytest -v

# 生成 HTML 报告
pytest --html=report.html

# 跳过慢速测试
pytest -m "not slow"
```

## 测试结构

```
tests/
├── conftest.py              # Fixtures 和配置
├── __init__.py
├── features/                # Gherkin feature 文件
│   ├── collections.feature
│   ├── indexing.feature
│   ├── search_fts.feature
│   ├── chunking.feature
│   └── hybrid_search.feature
├── test_collections.py      # Collection 管理步骤定义
├── test_indexing.py         # 文档索引步骤定义
├── test_search_fts.py       # 全文搜索步骤定义
├── test_chunking.py         # 文档分块步骤定义
└── test_hybrid_search.py    # 混合搜索步骤定义
```

## 添加新测试

1. 在 `features/` 目录创建 `.feature` 文件
2. 在对应的 `test_*.py` 文件添加步骤定义
3. 使用 `@given`, `@when`, `@then` 装饰器

## Feature 示例

```gherkin
Feature: My Feature
  As a user
  I want to do something
  So that I can achieve a goal

  Scenario: Something happens
    Given initial state
    When I do something
    Then I expect result
```
