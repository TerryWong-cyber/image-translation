# Image Translation

基于 PaddleOCR 3.x 与多模态大模型（Model Harbor / OpenAI 兼容聊天接口）的图片文字识别、翻译与回填服务，统一提供 REST API、静态工作台 API 与 MCP 接口，原图与译图统一经 File Service 持久化。

```text
外部调用方 / 静态工作台 / MCP 客户端
        │ HTTP / Multipart / Streamable HTTP
        ▼
Image Translation (:8000)
        ├─ REST:  POST /llm/image-translate          （公开 URL 同步翻译）
        ├─ 内部:  POST /internal/image-translate     （二进制图片流，默认关闭）
        ├─ 网页:  /api/web/images/*                  （上传、同步/异步翻译、文件代理）
        ├─ MCP:   /mcp                               （translate_image_from_url）
        └─ 依赖:  PaddleOCR 3.x ──▶ 模型网关 (/v1/chat/completions) ──▶ File Service (+ 可选 Task Service)
```

- **部署约束**：OCR 运行时为进程内单例，**每个服务实例只运行一个 Uvicorn worker**（多 worker 会重复加载 OCR 模型并倍增显存/内存）。
- **强配置校验**：所有配置统一经 `image_translation.config.get_settings()` 加载，启动时校验必填项、路径、提示词与词表，缺失或非法直接抛出 `ConfigurationError`。

## 快速开始

### 1. 准备独立环境并安装

建议使用独立虚拟环境，避免 PaddleOCR 3.x / PaddleX 的 OpenCV 依赖与 vLLM 等模型服务冲突：

```bash
conda create -n image-translation python=3.10 -y
conda activate image-translation
```

按目标硬件安装依赖：

| 场景 | 安装命令 |
| --- | --- |
| CPU 环境（含开发测试） | `python -m pip install -e '.[cpu,dev]' && python -m pip check` |
| GPU 环境（以 CUDA 13 / Blackwell 为例） | 先装 `python -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu130/`，再装 `python -m pip install -e '.[gpu,dev]' && python -m pip check` |
| 仅核心与测试（不含 Paddle） | `python -m pip install -e '.[dev]'` |

### 2. 配置并启动

```bash
cp .env.example .env
# 按需修改 .env 中的 OCR_DEVICE、LLM_API_BASE_URL、FILE_SERVICE_* 与字体路径
python server.py
```

默认监听 `0.0.0.0:8000`。启动后可通过探针检查服务与 OCR 就绪状态：

```bash
curl --fail http://127.0.0.1:8000/health/live
curl --fail http://127.0.0.1:8000/health/ready
```

## 对外接口

### 接口总览

| 路径 | 方式 | 说明 |
| --- | --- | --- |
| `POST /llm/image-translate` | 同步 REST | 接收完整 HTTP(S) 图片 URL，翻译并持久化至 File Service（路径可通过 `API_IMAGE_TRANSLATE_PATH` 自定义） |
| `POST /internal/image-translate` | 同步内部 | 接收原始图片字节流并返回译图字节流；默认关闭且不暴露在 OpenAPI |
| `POST /api/web/images/upload` | 网页上传 | Multipart 上传 `file`（JPG/PNG/WEBP，≤ 20 MiB），校验内容后存入 File Service |
| `POST /api/web/images/translate` | 网页同步 | 复用 URL 翻译流程，支持传可选 UUID `file_id` 自动续签链接 |
| `POST /api/web/images/tasks` | 网页异步 | 异步提交翻译任务（返回 `202`），配合 `GET /api/web/images/tasks/{native_id}` 轮询状态 |
| `GET /api/web/images/files/{file_id}/content` | 文件代理 | 以服务端身份向 File Service 流式读取文件（支持 `?download=true`，响应 `no-store`） |
| `POST /mcp` | MCP | Streamable HTTP 端点，提供 `translate_image_from_url` 工具 |
| `GET /health/live` / `/health/ready` | 健康探针 | 进程存活 / OCR 运行时就绪检查 |

### 1. 公开同步翻译（`POST /llm/image-translate`）

保持 HTTP 连接直至翻译完成，接受完整 HTTP(S) 图片 URL（不支持凭据或 `#fragment`）：

```bash
curl -X POST http://127.0.0.1:8000/llm/image-translate \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://example.com/image.png","language":"en_zh","segment":false}'
```

响应示例（包含短期链接及持久化的 `source_files[]` / `files[]` 元数据，每项含稳定 UUID `file_id`）：

```json
{
  "status": "success",
  "request_id": "generated-uuid",
  "source_url": "https://files.example.com/...",
  "source_files": [{"file_id": "...", "file_url": "..."}],
  "translated_url": "https://files.example.com/...",
  "files": [{"file_id": "...", "file_url": "..."}],
  "data": [],
  "duration_ms": 1234
}
```

- **下载安全与限制**：下载前逐跳检查重定向并固定解析到的公网 IP（保留原查询串，不转发调用方凭据与环境代理），拒绝压缩 HTTP 响应；需访问特定内网域名时通过 `API_URL_IMPORT_ALLOWED_HOSTS`（逗号分隔）放行。
- **默认输入上限**：单图 `20 MiB`、`4000 万` 像素、下载超时 `15 秒`、最多 `3` 次重定向（均可通过 `API_*` 变量调整；OCR 与模型上游各自沿用独立超时）。

### 2. 内部二进制翻译（`POST /internal/image-translate`）

仅在配置以下变量后启用（开启但未设 Token 会导致启动校验失败），同时建议在网关层限制仅允许内网访问：

```dotenv
API_BINARY_ENABLED=true
API_BINARY_TOKEN=replace-with-a-strong-service-token
```

```bash
curl -X POST 'http://127.0.0.1:8000/internal/image-translate?language=en_zh&segment=false' \
  -H "Authorization: Bearer $API_BINARY_TOKEN" \
  -H 'Content-Type: image/png' \
  --data-binary @input.png \
  --output translated.png
```

- 直接接收原始图片字节（不执行远程下载），解码校验后经 File Service 持久化原图与译图，并返回译图字节（JPEG/PNG/WebP/BMP/TIFF 保持原格式编码规则）。
- 响应头返回 `X-Request-ID`、`X-Source-File-ID` 与 `X-File-ID`（可用 `curl -D headers.txt` 捕获）；失败时仍返回 JSON 错误体。

### 3. 静态翻译工作台 API（`/api/web/images/*`）

供纯静态前端 `translation-web` 调用，服务端代持 `FILE_SERVICE_TOKEN`（严禁写入前端 `VITE_*` 变量）：

- **上传与续签**：`POST /api/web/images/upload` 校验文件扩展名与真实图片格式后上传，不自动重试；`translate` 与 `tasks` 传入 `file_id` 时先向 File Service 续签 URL（续签失败保留原 `file_id`）。
- **异步任务**：`POST /api/web/images/tasks` 单实例并发上限 `16`（超限返回 `429`），状态缓存在本机内存并同步上报至可选的 `task-service`；任务过期或服务重启后轮询返回 `404`。
- **文件代理**：`GET /api/web/images/files/{file_id}/content` 每次校验 File Service ACL，不支持 `Range` 请求头。
- **反向代理建议**：将前端路径（如 `/translation/api/images/`）反代至 `/api/web/images/`，请求体上限不低于 `21 MiB`，读取超时建议 `240 秒`。原生 `/llm/image-translate` 与 MCP 契约保持不变。

### 4. MCP 接入（`/mcp`）

同进程默认在 `http://127.0.0.1:8000/mcp` 暴露 Streamable HTTP 端点，提供工具：

```text
translate_image_from_url(image_url, language, segment=False, dry_run=False)
```

- 与公开 REST 共用下载、翻译与 File Service 持久化链路；调用时**必须显式指定 `language`**。
- 设置 `dry_run=true` 仅校验 URL 语法与参数并返回执行计划，不执行 DNS 解析、下载、OCR、翻译或上传。
- 本地调试：`npx -y @modelcontextprotocol/inspector` 并连接 `http://127.0.0.1:8000/mcp`。
- **安全提示**：`MCP_ALLOWED_HOSTS` 与 `MCP_ALLOWED_ORIGINS` 默认仅放行本机；对外暴露前须替换为精确域名/来源，并在网关层配置 TLS、鉴权与限流（服务本身未内置 OAuth）。

### 5. 错误码、失败语义与追踪

- **状态码**：`400` 无效图片或非法 URL、`401` 内部接口鉴权失败、`413` 图片超限、`415` 内部接口 `Content-Type` 不支持、`422` 请求体校验失败、`502` 下载/上游模型/文件服务异常、`504` 下载/OCR/模型超时、`500` 其他处理或存储异常。
- **严格失败策略**：识别、语种检测或翻译任一环节出现连接异常、非成功状态、截断或空译文，立即以 `502` 中止整次请求，不渲染也不上传残缺图片；未检测到文字的图片则正常返回。
- **请求追踪**：REST 响应（含处理错误）均携带 `X-Request-ID`（与 URL 响应体 `request_id` 一致；`422`/`401`/`415` 在分配 ID 前拦截）。本服务不直连业务数据库，业务任务记录由调用方或 `task-service` 维护。

## 语言方向与字体配置

`any_<target>` 模式自动检测源语言并翻译到目标语言；同时兼容 `en_zh`（REST 默认值）与 `zh_en`。

| 模式 | 目标语言 | 字体环境变量 |
| --- | --- | --- |
| `any_zh_cn` / `any_zh` | 简体中文（支持简繁互转，`any_zh` 为兼容别名） | `FONT_ZH_CN_FILE` |
| `any_zh_tw` | 繁体中文（台湾，支持简繁互转） | `FONT_ZH_TW_FILE` |
| `any_en` / `any_fr` / `any_de` / `any_nl` / `any_pt` / `any_es` / `any_it` / `any_id` | 英 / 法 / 德 / 荷 / 葡 / 西 / 意 / 印尼语 | `FONT_LATIN_FILE` |
| `any_ja` / `any_ko` | 日语 / 韩语 | `FONT_JA_FILE` / `FONT_KO_FILE` |
| `any_ar` | 现代标准阿拉伯语（Pillow 含 `libraqm` 时启用 RTL 排布） | `FONT_ARABIC_FILE` |
| `any_ru` | 俄语 | `FONT_CYRILLIC_FILE` |
| `any_th` / `any_vi` | 泰语 / 越南语 | `FONT_THAI_FILE` / `FONT_VIETNAMESE_FILE` |

- **回退与加载**：语种字体未配置时回退至 `FONT_FILE`（中文先回退 `FONT_ZH_FILE` 再回退 `FONT_FILE`）。字体路径在启动时读取、首次渲染对应语种时按需加载，部署前须确保对应 Noto 字体文件已就位。
- **字重渲染**：可变 Noto 字体（`*-VF.ttf`）在测量与绘制时均固定按 Medium（`500`）字重渲染；静态字体沿用文件内置字重（推荐使用 Medium 或 Semibold）。

## 运行配置与外部集成

环境变量优先于 `.env` 文件；可通过 `IMAGE_TRANSLATION_ENV_FILE` 指定其他配置文件。路由、提示词与不翻译词表变更均需重启生效（本地开发可开启 `SERVER_RELOAD=true`）。

### 核心配置速查

| 分组 | 关键变量与说明 |
| --- | --- |
| **服务与输入** | `SERVER_HOST`/`PORT`/`RELOAD`、`API_IMAGE_TRANSLATE_PATH`（默认 `/llm/image-translate`）、`API_BINARY_ENABLED`/`TOKEN`、`API_MAX_IMAGE_BYTES`（20 MiB）、`API_MAX_IMAGE_PIXELS`（40M）、`API_DOWNLOAD_TIMEOUT_SECONDS`（15）、`API_MAX_REDIRECTS`（3）、`API_URL_IMPORT_ALLOWED_HOSTS` |
| **OCR 运行时** | `OCR_DEVICE`（`cpu` 默认 / `gpu`）、`OCR_GPU_ID`（进程可见 GPU 索引，默认 `0`）、`OCR_VERSION`（默认 `PP-OCRv4`）、`OCR_REQUIRE_LOCAL_MODELS`、`OCR_*_MODEL_DIR`、`OCR_TASK_TIMEOUT_SECONDS`（180） |
| **模型网关** | `LLM_API_BASE_URL`、`LLM_CHAT_ENDPOINT`（默认 `/v1/chat/completions`）、`LLM_MODEL`（默认 `gemma4-26b-a4b`）、`LLM_API_KEY`、`LLM_BATCH_SIZE`（并发数，默认 `1`）、`LLM_TRANSLATION_TIMEOUT_SECONDS`、`LLM_RECOGNITION_TIMEOUT_SECONDS` |
| **提示词与词表** | `PROMPTS_DIR`（默认 `configs/prompts`，含 `vision.json` 与 `translations.json`）、`NO_TRANSLATE_TERMS_FILE`（默认 `configs/no_translate_terms.json`） |
| **MCP** | `MCP_ENABLED`（`true`）、`MCP_PATH`（`/mcp`）、`MCP_ALLOWED_HOSTS`、`MCP_ALLOWED_ORIGINS`、`MCP_MAX_CONCURRENCY`（`2`） |
| **文件服务** | `FILE_SERVICE_BASE_URL`、`FILE_SERVICE_TOKEN`、`FILE_SERVICE_STORAGE_NAMESPACE`（`default`）、`FILE_SERVICE_TIMEOUT_SECONDS`（`120`） |
| **任务跟踪（可选）** | `TASK_SERVICE_BASE_URL`、`TASK_SERVICE_TOKEN`、`TASK_SERVICE_OWNER_ID`、`TASK_SERVICE_DATABASE_URL`、`TASK_SERVICE_CONTEXT_TOKEN` |

### OCR 设备说明

设置 `OCR_DEVICE=gpu` 时须已安装匹配 CUDA 版本的 `paddlepaddle-gpu`。若运行时不支持 CUDA 或指定的 `OCR_GPU_ID` 不存在，启动会**立即失败，不会静默回退到 CPU**。`OCR_VERSION=PP-OCRv4` 保持现有效果基线，切换版本前建议完成图像质量回归测试。

### Model Harbor 聊天网关接入

OCR 视觉识别、语种检测与文本翻译统一调用 `LLM_API_BASE_URL` + `LLM_CHAT_ENDPOINT`（默认 `/v1/chat/completions`）：

- 将 `LLM_MODEL` 设为网关已注册的多模态模型（默认 `gemma4-26b-a4b`，网关与引擎须已启用图片输入），网关开启鉴权时配置 `LLM_API_KEY`。
- 请求显式关闭 thinking 和流式输出（`enable_thinking=false`、`stream=false`）；每段文本或图片独立请求，由 `LLM_BATCH_SIZE` 控制并发并保持输入顺序。

### File Service 接入

所有上传、URL 导入副本与译图结果均经 File Service 持久化，完整规范见 [文件服务接入](docs/file-service-integration.md)。若上传报 `401 invalid_service_identity`，请核对服务加载的 `FILE_SERVICE_TOKEN` 是否与文件服务一致，以及文件服务是否允许服务 Token 对应的无用户调用（`FILE_SERVICE_LEGACY_USER_ID`）。

### 跨工具任务管理（可选）

配置 `TASK_SERVICE_BASE_URL`、`TASK_SERVICE_TOKEN` 与 `TASK_SERVICE_DATABASE_URL`（或挂载 `task-service` 生成的 `.env.task-service`，进程环境优先）后自动接入同级 `task-service`；未配置时保持完全独立运行：

- 在共享执行边界统一登记任务，避免网页端与 MCP 重复记录。
- 跟踪状态与待报送快照保存在 PostgreSQL 的 `task_mgmt` schema（仅维护 `producer_*` 表，启动前由 `task-service` 执行 Alembic 迁移），支持多实例租约与内部 `/internal/task-tracking/*` 校准（无需暴露至公网）。
- 详细配置与表结构见同级 `task-service/README.md` 与 `task-service/docs/postgresql.md`。

## Docker 生产部署（GPU）

`Dockerfile.gpu` 为生产镜像（`Dockerfile` 仅为轻量开发镜像）：基于 CUDA 13 安装 PaddlePaddle GPU `3.3.0` 与 `.[gpu]`，并在**构建期**通过 ModelScope 快照 API 预下载 3 个固定英文 `PP-OCRv4` 模型至 `/opt/paddlex-cache/official_models`，同时写入 SHA-256 清单 `/opt/paddlex-cache/models.sha256.json`。

```text
PP-LCNet_x1_0_textline_ori
PP-OCRv4_mobile_det
en_PP-OCRv4_mobile_rec
```

- 构建期不导入 Paddle 推理运行时，**无需 GPU 或 `libcuda.so.1`**；容器启动前由入口脚本校验本地模型完整性，运行时不联网下载。
- 宿主机仅需兼容的 NVIDIA 驱动、Docker Engine、Docker Compose 与 NVIDIA Container Toolkit（无需安装 Conda、Paddle 或模型文件）。镜像体积主要由 PaddlePaddle GPU 及 CUDA/cuDNN 依赖决定，建议在 CI 构建推送私有仓库供生产拉取。

### 生产日常操作

生产 Compose 从 `.env.production` 读取容器配置，默认把宿主机端口 `8030` 映射到容器端口 `8000`。首次部署且该文件尚不存在时，运行 `cp .env.production.example .env.production`，填写实际模型网关、File Service 地址与凭据。直接运行 `python server.py` 时使用本地 `.env`。

**只改 `.env.production`**，重新创建容器即可加载新值。

```bash
docker compose -f docker-compose.production.yml up -d --force-recreate image-translation
docker compose -f docker-compose.production.yml ps
docker compose -f docker-compose.production.yml logs --tail=100 -f image-translation
```

**改了代码、依赖或镜像内的配置文件**，先构建生产镜像，再重新创建容器。

```bash
docker build -f Dockerfile.gpu -t image-translation:production .
docker compose -f docker-compose.production.yml up -d --force-recreate image-translation
docker compose -f docker-compose.production.yml ps
docker compose -f docker-compose.production.yml logs --since=2m image-translation
```

上述构建命令使用 Compose 的默认镜像标签。宿主机端口、绑定地址、物理 GPU 和镜像标签分别由 `IMAGE_TRANSLATION_PORT`、`IMAGE_TRANSLATION_BIND_ADDRESS`、`IMAGE_TRANSLATION_GPU_ID` 和 `IMAGE_TRANSLATION_IMAGE` 控制。按上述命令启动时，Compose 从 shell 或项目 `.env` 读取这四项；默认物理 GPU 为 `1`，对应容器内的 `OCR_GPU_ID=0`。

### 本地构建与运行（`docker-compose.yml`）

```bash
# 首次部署且 .env.production 尚不存在时，复制生产模板
test -f .env.production || cp .env.production.example .env.production
# 修改 LLM/File Service 地址、MCP 公网域名/来源，并选择暴露给容器的物理 GPU
export NVIDIA_VISIBLE_DEVICES=0

docker compose build
docker compose up -d
docker compose logs -f image-translation
```

CI 推送与生产拉取：

```bash
export IMAGE_TRANSLATION_IMAGE=registry.example.com/image-translation:0.1.0-gpu-cu130
docker compose build && docker compose push

# 生产主机（使用预构建镜像与 docker-compose.production.yml，默认映射 8030:8000 并只读挂载宿主机 Noto 字体）
docker compose -f docker-compose.production.yml pull
docker compose -f docker-compose.production.yml up -d

```

生产环境通过 `OCR_REQUIRE_LOCAL_MODELS=true` 与以下显式目录（见 `.env.production.example`）加载内置模型，运行时读取各目录 `inference.yml` 中的 `Global.model_name` 传给 PaddleOCR，避免与 SDK 默认模型混用：

```dotenv
OCR_TEXTLINE_MODEL_DIR=/opt/paddlex-cache/official_models/PP-LCNet_x1_0_textline_ori
OCR_DETECTION_MODEL_DIR=/opt/paddlex-cache/official_models/PP-OCRv4_mobile_det
OCR_RECOGNITION_MODEL_DIR=/opt/paddlex-cache/official_models/en_PP-OCRv4_mobile_rec
```

## 测试与项目结构

```bash
python -m pytest
```

默认仅收集 `tests/test_*.py` 单元测试（已启用 `importlib` 模式并排除 `tests/integration`）；`tests/integration/*_test.py` 为依赖真实 PaddleOCR 或上游服务的手动验证脚本，按需显式执行。

```text
image-translation/
├── server.py                        # Uvicorn 启动入口
├── configs/
│   ├── prompts/                     # vision.json（识别/语种检测）与 translations.json（翻译提示词）
│   └── no_translate_terms.json      # 分类不翻译术语表
├── scripts/                         # GPU 镜像构建期模型预下载、SHA-256 校验与容器入口脚本
├── docs/file-service-integration.md # File Service 接入规范
└── src/image_translation/
    ├── config.py / errors.py        # 强类型环境配置校验与统一异常体系
    ├── contracts/                   # 语言枚举与 REST/MCP 共享请求响应模型
    ├── api/                         # main.py（REST/内部/健康）、web.py（工作台）、tasks.py（异步任务）
    ├── mcp/                         # MCP Streamable HTTP 服务端与工具定义
    ├── services/                    # 共享核心编排（解码、持久化、OCR、翻译与回填）
    ├── runtime/                     # 进程内 OCR Worker 生命周期管理
    ├── clients/                     # 模型网关、安全图片下载、File Service 与 Task Service 客户端
    ├── components/                  # PaddleOCR 3.x 适配、文本框合并、术语过滤、字体排版渲染
    └── utils/                       # 图片切分/编码、LLM 识别与翻译调用封装
```
