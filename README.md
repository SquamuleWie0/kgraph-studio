# KGraph Studio

KGraph Studio 是一个可本地部署的知识图谱构建与图谱增强检索系统，提供两个 Web 入口：

- `/kg-builder`：导入文档、解析与索引、调用 LLM 抽取实体关系、生成可版本化知识图谱。
- `/hetero-rag`：运行 Dense、BM25、Hybrid、PPR 检索，以及纯文本或图增强的多跳问答，返回答案、引用、检索轨迹和调用用量。

## 功能边界

系统将资料、图谱版本、任务状态和模型调用记录关联起来。资料更新后，旧图会被标记为过期；图增强回答会记录所使用的图版本、候选段落与回退信息。在线建图和问答均需先确认任务，模型密钥只从服务端环境读取。

本仓库是可运行源码发布包，不含用户资料、模型密钥、运行缓存、实验数据集、逐题结果或论文评测材料。图检索已接入业务流程，但其研究效果需要在统一基准与相同条件下另行评估，不能据此推断优于任何基线。

## 源码模块

### 前端：`web/src/`

- `pages/GraphBuilder.tsx`：资料导入、知识图谱构建、版本查看与回滚页面。
- `pages/RagConsole.tsx`：图增强问答、检索结果、引用、轨迹、token 与费用展示页面。
- `components/GraphCanvas.tsx`：图谱可视化。
- `components/PaidTaskPanel.tsx`：模型调用的估算、确认和任务状态展示。
- `api.ts`、`types.ts`：前后端 API 调用与类型定义。

### 后端：`src/kgrag/`

- `web.py`：FastAPI Web API、登录会话、工作区、检索与任务接口。
- `web_ingest.py`：TXT、Markdown、HTML、PDF、DOCX、ZIP 和网页资料导入、解析、切分及安全约束。
- `web_jobs.py`、`web_tasks.py`：后台建图/问答任务、图版本管理、任务确认、恢复，以及 token/费用/调用回执记录。
- `graph/extract.py`、`graph/build.py`：LLM 实体关系（三元组）抽取和异构知识图谱构建。
- `graph/ppr.py`、`graph/seed.py`、`graph/relations.py`：图种子生成、关系约束与 Personalized PageRank 图检索。
- `graph/adaptive.py`：G6 自适应图检索辅助逻辑，包括桥接实体排序、证据确认和冗余抑制。
- `pipeline.py`、`ircot.py`、`reader.py`：图增强多跳 RAG、IRCoT 检索规划、答案生成、引用核验与回退。

## 快速开始

需要 Python 3.11+、Node.js/npm，以及 `uv`。

```bash
uv sync
cd web && npm install && npm run build && cd ..
PYTHONPATH=src .venv/bin/python -m pytest -q
./kgr web --host 127.0.0.1 --port 8765
```

打开 `http://127.0.0.1:8765/kg-builder` 创建知识图谱，或打开 `http://127.0.0.1:8765/hetero-rag` 使用检索与问答。

本地资料检索不需要在线模型。若要使用 LLM 建图或问答，在服务端设置 OpenAI 兼容接口：

```bash
export KG_LLM_BASE_URL='https://your-provider.example/v1'
export KG_LLM_MODEL='your-model'
export KG_LLM_API_KEY='your-server-side-key'
```

不要将密钥写入仓库、浏览器配置、任务记录或提交历史。

## 核验

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
cd web && npm run build
```

详细运行、验收与安全边界见 [docs/WEB_SYSTEMS.md](docs/WEB_SYSTEMS.md)。软著源码交接说明见 [docs/SOFTWARE_COPYRIGHT_HANDOFF.md](docs/SOFTWARE_COPYRIGHT_HANDOFF.md)。

## License

MIT，见 [LICENSE](LICENSE)。
