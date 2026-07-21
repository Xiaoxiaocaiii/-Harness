# pico/providers/clients.py — 开发说明文档

## 1. 文件概述

`clients.py` 是 pico-Harness 项目中的**模型后端适配层**，位于架构的 **Infrastructure / Adapter** 层级。

```
CLI (cli.py)  →  Runtime (runtime.py)  →  AgentLoop (agent_loop.py)
                                                │
                                    model_client.complete(prompt)
                                                │
                              ┌─────────────────┴──────────────────┐
                              │         clients.py (本文件)         │
                              │  Ollama │ OpenAICompat │ AnthropicCompat │ Fake │
                              └────────────────────────────────────┘
```

**定位**：将 Ollama、OpenAI-compatible、Anthropic-compatible 三种异构 HTTP API 统一封装为单一的 `complete(prompt, max_new_tokens) -> str` 接口。上层 runtime 不感知底层协议差异。

**设计原则**：面向接口编程。四个客户端类实现相同的 `complete()` 方法签名，调用方拿到任意一个实例即可直接使用，无须分支判断。

**模块依赖**：仅使用 Python 标准库（`json`, `time`, `urllib`），零第三方依赖。

## 2. 核心功能清单

| # | 能力 | 说明 |
|---|------|------|
| 1 | **Ollama 本地调用** | 对接 `POST /api/generate`，支持 temperature/top_p 采样控制 |
| 2 | **OpenAI Responses API 调用** | 对接 `POST /v1/responses`（新版 API），支持 SSE 流式 + 普通 JSON 两种返回 |
| 3 | **Anthropic Messages API 调用** | 对接 `POST /v1/messages`，使用 `x-api-key` 鉴权 + `anthropic-version` 版本头 |
| 4 | **Prompt 缓存支持** | 对 openai.com / right.codes 域名自动启用 `prompt_cache_key` / `prompt_cache_retention` |
| 5 | **多厂商返回格式归一化** | 4 层回退提取文本：`output_text` → `output[].content[].text` → `choices[0].message.content` → 空 |
| 6 | **SSE 流式解析** | 支持 `delta` 增量拼接、`done` 完整返回、`response.completed` 等多种事件类型 |
| 7 | **Token 用量统一** | `input_tokens`/`prompt_tokens`、`output_tokens`/`completion_tokens` 双字段名兼容 |
| 8 | **指数退避重试** | 3 次重试，5xx / 网络错误触发，间隔 0.5s → 1.0s → 1.5s |
| 9 | **测试替身** | `FakeModelClient` 返回预置输出列表，零网络开销，记录全部 prompts 供断言 |
| 10 | **URL 自动标准化** | `_normalize_versioned_base_url` 自动追加 `/v1` 后缀 |

## 3. 类 / 核心对象说明

### 3.1 `FakeModelClient`

测试替身，不发起网络请求，按 FIFO 顺序返回预置输出。

| 项目 | 内容 |
|------|------|
| **职责** | 模拟模型调用，用于单元测试、集成测试 |
| **构造函数** | `__init__(self, outputs: list[str])` |
| **核心方法** | `complete(prompt: str, max_new_tokens: int, **kwargs) -> str` |
| **实例属性** | `outputs: list`, `prompts: list[str]`（累积记录所有收到的 prompt）, `supports_prompt_cache: bool = False`, `last_completion_metadata: dict = {}` |
| **异常** | `RuntimeError("fake model ran out of outputs")` — 预置答案耗尽 |
| **典型用法** | 见 §4.1 |

### 3.2 `OllamaModelClient`

对接本地 Ollama 服务的 `/api/generate` 端点。

| 项目 | 内容 |
|------|------|
| **职责** | 封装 Ollama HTTP API |
| **构造函数** | `__init__(self, model: str, host: str, temperature: float, top_p: float, timeout: int)` |
| **核心方法** | `complete(prompt: str, max_new_tokens: int, **kwargs) -> str` |
| **关键参数** | `host` 尾部斜杠自动去除；payload 固定 `stream=False, raw=False, think=False` |
| **异常** | `RuntimeError` — HTTP 错误（含状态码+响应体） / 网络不可达（含排查提示） / API 返回 error 字段 |
| **不支持** | prompt cache（`supports_prompt_cache = False`） |

### 3.3 `OpenAICompatibleModelClient`

对接所有遵循 OpenAI Responses API 协议的兼容后端。

| 项目 | 内容 |
|------|------|
| **职责** | 封装 OpenAI-compatible HTTP API，处理 SSE / JSON 双模式返回 |
| **构造函数** | `__init__(self, model: str, base_url: str, api_key: str, temperature: float \| None, timeout: int)` |
| **核心方法** | `complete(prompt: str, max_new_tokens: int, prompt_cache_key: str \| None = None, prompt_cache_retention: str \| None = None) -> str` |
| **缓存策略** | 仅当 `base_url` 包含 `openai.com` 或 `right.codes` 时启用（`supports_prompt_cache` 动态判定） |
| **鉴权** | `Authorization: Bearer {api_key}` |
| **接口路径** | `{base_url}/responses` |
| **重试** | 3 次，5xx/URLError/RemoteDisconnected 触发，指数退避 0.5×(attempt+1) 秒 |
| **流式检测** | `Content-Type: text/event-stream` 或响应体以 `data:` 开头 → SSE 解析；否则 JSON 解析 |
| **元数据** | `last_completion_metadata` 包含 `input_tokens`, `output_tokens`, `total_tokens`, `cached_tokens`, `cache_hit`, `prompt_cache_key`, `prompt_cache_retention`, `prompt_cache_supported` |

### 3.4 `AnthropicCompatibleModelClient`

对接所有遵循 Anthropic Messages API 协议的兼容后端（包括 DeepSeek 的 Anthropic 兼容端点）。

| 项目 | 内容 |
|------|------|
| **职责** | 封装 Anthropic-compatible HTTP API |
| **构造函数** | `__init__(self, model: str, base_url: str, api_key: str, temperature: float \| None, timeout: int)` |
| **核心方法** | `complete(prompt: str, max_new_tokens: int, prompt_cache_key=None, prompt_cache_retention=None) -> str` |
| **鉴权** | `x-api-key: {api_key}`（非 Bearer 方式）；`anthropic-version: 2023-06-01`（必带） |
| **接口路径** | `{base_url}/messages` |
| **不支持** | prompt cache（参数被显式 `del` 丢弃）；无 `last_completion_metadata` 填充 |
| **重试** | 与 OpenAI 客户端完全相同的 3 次指数退避重试策略 |

### 3.5 辅助函数

| 函数 | 签名 | 用途 |
|------|------|------|
| `_normalize_versioned_base_url` | `(base_url) -> str` | 字符串化 → 去尾斜杠 → 补 `/v1` |
| `_extract_openai_text` | `(data: dict) -> str` | 4 层回退提取回答文本 |
| `_extract_openai_text_from_sse` | `(body_text: str) -> str` | SSE 流文本提取（旧版，仅返回文本） |
| `_extract_openai_response_from_sse` | `(body_text: str) -> tuple[str, dict]` | SSE 流文本 + 完整 response 对象（新版，用于元数据） |
| `_extract_usage_cache_details` | `(data: dict) -> dict` | 统一 token 用量 / 缓存命中字段名 |
| `_extract_anthropic_text` | `(data: dict) -> str` | 从 `content[type=text]` 提取 Claude 回答 |

## 4. 对外调用接口

### 4.1 测试场景：FakeModelClient

```python
from pico.providers.clients import FakeModelClient

client = FakeModelClient(outputs=["Hello, world!", "Second response"])
answer = client.complete("Any prompt", max_new_tokens=100)
# → "Hello, world!"
assert client.prompts == ["Any prompt"]
```

### 4.2 本地 Ollama

```python
from pico.providers.clients import OllamaModelClient

client = OllamaModelClient(
    model="qwen3.5:4b",
    host="http://127.0.0.1:11434",
    temperature=0.2,
    top_p=0.9,
    timeout=300,
)
text = client.complete("什么是 pico？", max_new_tokens=512)
```

### 4.3 OpenAI 兼容（含 right.codes Codex）

```python
from pico.providers.clients import OpenAICompatibleModelClient

client = OpenAICompatibleModelClient(
    model="gpt-5.4",
    base_url="https://www.right.codes/codex/v1",
    api_key="sk-...",
    temperature=0.2,
    timeout=300,
)
text = client.complete(
    "Explain this code",
    max_new_tokens=512,
    prompt_cache_key="prefix:v1",
    prompt_cache_retention="1h",
)
# token 用量通过 client.last_completion_metadata 访问
print(client.last_completion_metadata)  # {"input_tokens": 150, "output_tokens": 80, ...}
```

### 4.4 Anthropic 兼容（含 DeepSeek / right.codes Claude）

```python
from pico.providers.clients import AnthropicCompatibleModelClient

# DeepSeek 走 Anthropic 兼容路径
client = AnthropicCompatibleModelClient(
    model="deepseek-v4-pro",
    base_url="https://api.deepseek.com/anthropic",
    api_key="sk-...",
    temperature=0.2,
    timeout=300,
)
text = client.complete("Write a hello world in Python", max_new_tokens=512)
```

### 4.5 典型生产用法（通过 cli.py 自动装配）

```python
from pico.cli import build_agent

agent = build_agent(args)       # args 来自 argparse
answer = agent.ask("fix tests") # 内部调用 agent.model_client.complete()
```

## 5. 关键逻辑流程

### 5.1 请求完整链路（以 OpenAICompatibleModelClient 为例）

```
complete(prompt, max_new_tokens, prompt_cache_key, prompt_cache_retention)
  │
  ├─ 1. 清空 last_completion_metadata
  ├─ 2. 组装 payload
  │     ├─ model, input[].content[].text = prompt
  │     ├─ max_output_tokens, stream=False
  │     ├─ temperature (if not None)
  │     └─ prompt_cache_key / prompt_cache_retention (if supports_prompt_cache)
  ├─ 3. 构造 headers
  │     ├─ Content-Type: application/json
  │     ├─ Accept: application/json
  │     ├─ User-Agent: pico/0.1
  │     └─ Authorization: Bearer {api_key} (if api_key set)
  ├─ 4. 重试循环 (max 3 attempts)
  │     ├─ urllib.request.urlopen(POST /responses, timeout)
  │     ├─ 成功 → break
  │     ├─ HTTPError(code >= 500) → sleep(0.5 * (attempt+1)) → continue
  │     ├─ HTTPError(code < 500) → raise RuntimeError
  │     └─ URLError / RemoteDisconnected → sleep → continue 或 raise
  ├─ 5. 响应判定
  │     ├─ Content-Type: text/event-stream 或以 "data:" 开头
  │     │   └─ _extract_openai_response_from_sse(body_text) → (text, response_data)
  │     │       └─ 存入 last_completion_metadata (含 usage / cache 信息)
  │     └─ 否则
  │         └─ json.loads(body_text) → _extract_openai_text(data)
  │             └─ 存入 last_completion_metadata
  └─ 6. 返回 text (str)
```

### 5.2 鉴权方式差异

| 客户端 | Header | 备注 |
|--------|--------|------|
| Ollama | 无 | 本地服务，无需鉴权 |
| OpenAI 兼容 | `Authorization: Bearer {key}` | 符合 OAuth 2.0 Bearer Token 规范 |
| Anthropic 兼容 | `x-api-key: {key}` | Anthropic 自定义头；额外带 `anthropic-version: 2023-06-01` |

### 5.3 重试策略

```
attempt 0: 请求 → 失败(5xx/网络) → sleep 0.5s
attempt 1: 请求 → 失败(5xx/网络) → sleep 1.0s
attempt 2: 请求 → 失败 → 直接抛出 RuntimeError (不再重试)
```

- 仅对 **5xx 服务端错误** 和 **网络层异常**（`URLError`, `RemoteDisconnected`）重试
- 4xx 客户端错误（鉴权失败、参数错误等）**不重试**，直接抛出
- OpenAI 和 Anthropic 客户端使用完全相同的重试逻辑

### 5.4 SSE 流式文本提取优先级

```
1. 事件类型 == "response.output_text.done"  → 直接取 event.text
2. 事件含 "part" 字段                       → 取 part.text
3. 事件含 "item" 字段                       → 复用 _extract_openai_text({"output": [item]})
4. 事件含 "response" 字段                    → 提取 response 内文本；若 type=response.completed，同时返回完整 response 对象
5. 兜底                                     → 对整个 event 调用 _extract_openai_text
6. 所有行处理完毕                           → 拼接 delta 碎片
7. 最后回退                                 → 从 last_response 提取
```

## 6. 配置依赖

### 6.1 零第三方依赖

本文件仅使用 Python 标准库：`json`, `time`, `http.client`, `urllib.error`, `urllib.request`。无需 `pip install` 任何额外包。

### 6.2 环境变量依赖

客户端自身**不直接读取环境变量**。所有 API key、base URL、model 名称均由调用方（`cli.py:_build_model_client()`）在实例化时传入。调用方使用的环境变量如下：

| Provider | 环境变量（按优先级） | 说明 |
|----------|---------------------|------|
| Ollama | 无 | host/model 由 CLI 参数或默认值提供 |
| OpenAI | `PICO_OPENAI_API_KEY` → `OPENAI_API_KEY` → `PICO_RIGHT_CODES_API_KEY` → `RIGHT_CODES_API_KEY` → `PICO_ANTHROPIC_API_KEY` → `ANTHROPIC_API_KEY` | 6 级回退链 |
| OpenAI | `PICO_OPENAI_API_BASE` → `OPENAI_API_BASE` | base URL |
| OpenAI | `PICO_OPENAI_MODEL` → `OPENAI_MODEL` | 模型名 |
| Anthropic | `PICO_ANTHROPIC_API_KEY` → `ANTHROPIC_API_KEY` → `PICO_RIGHT_CODES_API_KEY` → `RIGHT_CODES_API_KEY` → `PICO_OPENAI_API_KEY` → `OPENAI_API_KEY` | 6 级回退链 |
| Anthropic | `PICO_ANTHROPIC_API_BASE` → `ANTHROPIC_API_BASE` | base URL |
| Anthropic | `PICO_ANTHROPIC_MODEL` → `ANTHROPIC_MODEL` | 模型名 |
| DeepSeek | `PICO_DEEPSEEK_API_KEY` → `DEEPSEEK_API_KEY` | 2 级回退链 |
| DeepSeek | `PICO_DEEPSEEK_API_BASE` → `DEEPSEEK_API_BASE` | base URL |
| DeepSeek | `PICO_DEEPSEEK_MODEL` → `DEEPSEEK_MODEL` | 模型名 |

### 6.3 默认值常量

```python
# 定义在 cli.py，在客户端无显式传参时用作兜底
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_HOST  = "http://127.0.0.1:11434"
DEFAULT_OPENAI_MODEL = "gpt-5.4"
DEFAULT_OPENAI_BASE_URL = "https://www.right.codes/codex/v1"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"
DEFAULT_ANTHROPIC_BASE_URL = "https://www.right.codes/claude/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/anthropic"
DEFAULT_PROVIDER = "deepseek"
```

## 7. 异常与错误处理

| 异常类型 | 触发条件 | 错误信息示例 | 排查/修复 |
|----------|---------|-------------|----------|
| `RuntimeError` | Ollama HTTP 非 200 | `Ollama request failed with HTTP 404: ...` | 检查 model 名称是否正确、是否已 `ollama pull` |
| `RuntimeError` | Ollama 网络不可达 | `Could not reach Ollama. Make sure ollama serve is running...` | 执行 `ollama serve` 启动服务 |
| `RuntimeError` | Ollama API 返回 error 字段 | `Ollama error: ...` | 查看 Ollama 服务端日志 |
| `RuntimeError` | OpenAI HTTP 4xx | `OpenAI-compatible request failed with HTTP 401: ...` | 检查 API key 是否正确/过期 |
| `RuntimeError` | OpenAI HTTP 5xx (已耗尽重试) | `OpenAI-compatible request failed with HTTP 500: ...` | 检查后端服务状态 |
| `RuntimeError` | OpenAI 网络不可达 (已耗尽重试) | `Could not reach the OpenAI-compatible backend. Base URL: ...` | 检查 base_url 连通性、防火墙、代理设置 |
| `RuntimeError` | OpenAI SSE 无法提取文本 | `OpenAI-compatible error: could not extract text from event stream response` | 后端返回了 SSE 但格式不被识别，需检查实际返回结构 |
| `RuntimeError` | OpenAI 返回非 JSON | `OpenAI-compatible error: backend returned non-JSON content...` | 检查 base_url 是否正确，可能指向了返回 HTML 的地址 |
| `RuntimeError` | OpenAI API 返回 error 字段 | `OpenAI-compatible error: {data['error']}` | 解析 error 详情，常见：额度不足、模型不存在 |
| `RuntimeError` | Anthropic HTTP 4xx/5xx | `Anthropic-compatible request failed with HTTP 403: ...` | 检查 x-api-key 权限和 anthropic-version 兼容性 |
| `RuntimeError` | Anthropic 网络不可达 | `Could not reach the Anthropic-compatible backend...` | 同 OpenAI 网络排查 |
| `RuntimeError` | Anthropic 返回非 JSON | `Anthropic-compatible error: backend returned non-JSON content...` | 同 OpenAI JSON 排查 |
| `RuntimeError` | Anthropic 无法提取文本 | `Anthropic-compatible error: could not extract text from response` | content 数组中无 `type=text` 项，检查模型返回格式 |
| `RuntimeError` | FakeModelClient 答案耗尽 | `fake model ran out of outputs` | 测试用例的预置答案数量少于 agent 调用次数，增加 outputs 元素 |

### 异常处理模式

所有客户端遵循 "**内部捕获 → 包装为 RuntimeError → 附带排查信息**" 模式：

```
原始异常 (urllib.error.HTTPError / URLError / RemoteDisconnected)
    → 捕获
    → 包装为 RuntimeError (含状态码 / 响应体 / host / model 等上下文)
    → raise from exc (保留原始异常链)
```

## 8. 修改注意事项

### 8.1 修改禁忌

1. **不得修改 `complete()` 方法签名**。该方法是四个客户端的统一接口契约，runtime / AgentLoop 直接依赖此签名。如需新增参数，必须以 `**kwargs` 或带默认值的关键字参数形式添加，确保向后兼容。

2. **不得在客户端中直接读取 `os.environ`**。API key、base URL 等配置由调用方（`cli.py:_build_model_client()`）在实例化时注入。客户端内直接读环境变量会破坏依赖反转、导致测试不可控。

3. **不得引入第三方 HTTP 库（requests/httpx/aiohttp）**。项目约束为 stdlib-only runtime。`urllib` 是目前唯一的 HTTP 依赖。

4. **`_extract_openai_text` 只增不删**。该函数的 4 层回退方案对应多种 OpenAI 兼容厂商的返回格式。删除任何一层都可能导致某个厂商的适配断裂。新增厂商格式时按优先级追加新层。

5. **SSE 解析的 `continue` 不可删除**。SSE 事件处理链中的 `continue` 控制流（delta 事件后跳过后续检查）是有意设计。错误合并事件处理分支会导致文本重复提取。

6. **重试逻辑需要 OpenAI / Anthropic 两端同步**。两个真实客户端的重试策略应保持一致。如修改一端的重试次数/退避算法/触发条件，必须同步修改另一端。

### 8.2 兼容性提示

- **Provider 自动识别**：`OpenAICompatibleModelClient.supports_prompt_cache` 通过 base_url 域名动态判定。新增缓存兼容后端时，在 `__init__` 的 `any(...)` 中添加对应域名即可。
- **DeepSeek 归属**：DeepSeek 使用 `AnthropicCompatibleModelClient`（因其 API 为 Anthropic Messages 格式）。不要将 DeepSeek 错误地接入 `OpenAICompatibleModelClient`。
- **`_normalize_versioned_base_url` 的 `/v1` 行为**：如果 base_url 本身不以 `/v1` 结尾则会自动追加。如果传入的 base_url 已包含 `/v1`（如 `https://api.openai.com/v1`），函数不做修改。这意味着**不支持非 `/v1` 路径的端点**，如有需要应修改此函数逻辑。
- **流式检测的启发式判定**：`body_text.lstrip().startswith("data:")` 是一个宽松的 SSE 检测方式。如果普通 JSON 返回中恰好以 `data:` 开头（极端边缘情况），会被误判为 SSE。此判定方式已稳定运行，如需修改应有对应的回归测试。
