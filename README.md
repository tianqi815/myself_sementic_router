# myself_sementic_router

一个可独立迁移的双通道语义路由服务（NLP 通道 + Embedding 通道 + 融合决策）。

## 1. 功能概览

- 提供意图预测接口：`/predict`、`/predict/batch`
- 支持路由样本管理：增删改查、CSV/XLSX 导入导出
- Embedding 通道默认走 Qdrant 向量索引
- 支持 Embedding 通道热重载：`/admin/embedding/reload`

## 2. 目录说明

- `api.py`：FastAPI 入口
- `router_service.py`：双通道编排与融合逻辑
- `embedding_channel.py`：semantic-router + 向量检索逻辑
- `nlp_client.py`：外部 NLP 通道调用
- `routes_store.py`：`routes.json` 与 CSV/XLSX 的读写
- `download_model.py`：离线下载模型到 `local_model/`
- `local_model/`：本地 embedding 模型目录（需准备）

## 3. 环境安装

建议 Python 3.10+

```bash
pip install -r requirements.txt
```

## 4. Qdrant 安装与配置（重点）

### 4.1 本机 Docker 安装（推荐）

```bash
docker run -d --name qdrant ^
  -p 6333:6333 -p 6334:6334 ^
  -v qdrant_storage:/qdrant/storage ^
  qdrant/qdrant
```

启动后默认地址：`http://localhost:6333`

### 4.2 配置项位置

在 `config.py` 的 `EmbeddingChannelConfig` 中配置：

- `index_backend`：`"qdrant"` 或 `"local"`
- `qdrant_url`：例如 `http://localhost:6333`
- `qdrant_collection_name`：集合名
- `qdrant_timeout`：超时秒数
- `qdrant_api_key`：若使用云服务可设置

默认配置已经可直接连接本机 Qdrant。

### 4.3 快速检查 Qdrant 是否可用

服务启动后可访问：

- `GET /health`
- `GET /admin/index?force_init=true`

如果 `embedding_ready=true` 且 `index_debug` 有数据，说明向量索引正常。

## 5. 本地模型准备

默认模型路径：

- `local_model/Qwen_embedding_model`

可通过脚本下载模型（示例）：

```bash
python download_model.py ^
  --repo-id sentence-transformers/all-MiniLM-L6-v2 ^
  --out-dir local_model/all-MiniLM-L6-v2
```

如果你已有离线模型（如 Qwen embedding），请放到 `local_model/` 下，并修改 `config.py` 的 `model_name` 指向该目录。

## 6. 运行服务

在当前目录执行：

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 9000
```

测试接口：

```bash
curl -X POST "http://127.0.0.1:9000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"晉海會所籃球場實木地板穀起的時間線\"}"
```

## 7. 迁移建议

要把本模块迁移给他人，至少包含以下内容：

- `*.py`
- `routes.json`
- `requirements.txt`
- `local_model/`（或明确模型下载步骤）

并确保对方有可访问的 NLP 通道服务地址（`NLPChannelConfig.base_url`）。
