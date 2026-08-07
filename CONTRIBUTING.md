# Contributing

感谢你考虑为本项目贡献代码。请遵循以下规范。

---

## 代码提交规范

### Commit Message 格式

遵循 [Conventional Commits](https://www.conventionalcommits.org/)：

```
<type>(<scope>): <subject>

[body]

[footer]
```

**Type**：

| Type | 说明 |
|------|------|
| `feat` | 新功能 |
| `fix` | Bug 修复 |
| `docs` | 文档变更 |
| `style` | 代码格式（不影响逻辑） |
| `refactor` | 重构 |
| `test` | 测试相关 |
| `chore` | 构建/工具/依赖变更 |

**示例**：

```
feat(rag): 添加 BGE Reranker 重排序支持
fix(vector_store): 修复 API Key 为空时的初始化崩溃
docs(readme): 补充 Docker 部署章节
```

### 分支策略

- `main` — 稳定主分支，只通过 PR 合入
- `feat/*` — 功能开发分支
- `fix/*` — Bug 修复分支

---

## 开发流程

### 1. Fork 并克隆

```bash
git clone <your-fork-url>
cd data
```

### 2. 创建分支

```bash
git checkout -b feat/my-feature
```

### 3. 安装开发依赖

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. 开发与测试

```bash
# 运行现有测试
python3 -m pytest tests/ -v

# 添加新测试
# 编辑 tests/ 目录下的测试文件

# 启动应用验证
streamlit run app.py
```

### 5. 提交前检查

```bash
# 确认密钥未泄露
grep -r 'sk-' src/ app.py --include='*.py' | grep -v 'os.getenv' | grep -v 'config\.'

# 确认测试通过
python3 -m pytest tests/ -q

# 确认无语法错误
python3 -c "import ast; [ast.parse(open(f).read()) for f in ['app.py','src/api.py','src/document_loader.py','src/vector_store.py','src/reranker.py','src/rag_engine.py','src/exceptions.py','config/settings.py']]"
```

### 6. 提交并推送

```bash
git add .
git commit -m "feat(scope): description"
git push origin feat/my-feature
```

### 7. 发起 Pull Request

在 GitHub 上创建 PR，描述变更内容、测试情况和截图（如有 UI 变更）。

---

## 代码风格

- 遵循 PEP 8
- 所有函数须包含 docstring（Google 风格）
- 所有函数参数和返回值须包含类型提示
- 使用项目自定义异常类（`src/exceptions.py`），避免抛出裸 `Exception`

---

## 环境变量

- 所有可配置项通过 `config/settings.py` 从 `.env` 读取
- 新配置项必须在 `.env.example` 中添加注释说明
- 敏感信息（密钥、Token）不得硬编码在代码中
