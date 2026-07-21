"""模型后端适配层。
runtime 只关心一件事：给我一个 prompt，我拿回一段文本。
不同 provider 在 HTTP 接口、响应结构、是否支持 prompt cache 上都有差异，
这些差异都在这里被抹平成统一的 complete() 接口。

整个文件的设计思想就是面向接口编程：
三个真实客户端 + 一个测试客户端，全都实现 complete(prompt, max_new_tokens, ...) 方法
上层 runtime 不用管底层是谁，拿到一个客户端对象直接调 complete() 就行
想换模型，只需要换一个客户端实例，上层代码一行不用改
所有差异（请求格式、鉴权方式、返回结构、流式 / 非流式、缓存支持）全部封装在客户端内部
"""

import json
import time
from http.client import RemoteDisconnected
import urllib.error
import urllib.request

OPENAI_COMPATIBLE_USER_AGENT = "pico/0.1"

# 定义一个"假模型客户端"类，不真的调用大模型，预存好答案直接返回，测试时不用联网、不花钱
class FakeModelClient:
    def __init__(self, outputs):            # 初始化构造方法，创建对象时传入预定义的答案列表
        self.outputs = list(outputs)        # 把传入的答案转成列表存起来，每次调用 complete 就弹出第一个
        self.prompts = []                   # 空列表，用来记录所有收到过的提问，测试时可以断言有没有传对 prompt
        self.supports_prompt_cache = False  # 标记这个假客户端不支持 prompt 缓存，和真实客户端保持统一字段
        self.last_completion_metadata = {}  # 空字典，存上次调用的元数据（token 用量等），也是为了接口统一

    def complete(self, prompt, max_new_tokens, **kwargs):        # 统一的调用方法，参数和真实客户端完全一致：prompt、最大输出token、其他可选参数
        self.prompts.append(prompt)                              # 把收到的 prompt 存进列表，方便测试时检查
        if not getattr(self, "last_completion_metadata", None):  # 如果元数据字典不存在就创建一个，避免报错
            self.last_completion_metadata = {}
        if not self.outputs:                                     # 如果预存的答案用完了，直接抛异常，提醒测试者
            raise RuntimeError("fake model ran out of outputs")
        return self.outputs.pop(0)                               # 弹出列表第一个答案返回，模拟大模型输出


# Ollama是本地部署开源大模型的工具，专门对接本地Ollama服务
class OllamaModelClient:
    def __init__(self, model, host, temperature, top_p, timeout):  # 初始化参数
        self.model = model                                         # 模型名
        self.host = host.rstrip("/")                               # host = Ollama服务地址，去掉地址末尾多余的斜杠，防止拼接路径时出现双斜杠
        self.temperature = temperature                             # 温度
        self.top_p = top_p                                         # 采样参数
        self.timeout = timeout                                     # 超时时间
        self.supports_prompt_cache = False                         # Ollama 当前不支持项目的 prompt 缓存机制，标记为 False
        self.last_completion_metadata = {}                         # 元数据字典，统一接口字段

    def complete(self, prompt, max_new_tokens, **kwargs):
        # Ollama 当前不支持我们这里接入的 prompt cache 语义，所以 runtime 传下来的缓存参数会被忽略。
        self.last_completion_metadata = {}                         # 每次新调用前清空上次的元数据，避免数据残留
        payload = {                                                # 组装请求体 payload
            "model": self.model,                                   # 用哪个模型
            "prompt": prompt,                                      # 用户输入的 promgt
            "stream": False,                                       # 不要流式输出，一次性返回全部结果
            "raw": False,                                          # 不用原始模式，Ollama会自动套提示词模板
            "think": False,                                        # 不输出思考过程（针对深度思考模型）
            "options": {
                "num_predict": max_new_tokens,                     # 最多生成多少 token（对应上层的 max_new_tokens）
                "temperature": self.temperature,                   # 温度值
                "top_p": self.top_p,                               # 采样参数
            },
        }
        request = urllib.request.Request(                          # 构造HTTP请求
            self.host + "/api/generate",                           # 拼接完整接口地址，Ollama的生成接口就是 /api/generate
            data=json.dumps(payload).encode("utf-8"),              # 先把Python字典转成JSON字符串，再转成utf-8字节（HTTP请求体必须是字节）
            headers={"Content-Type": "application/json"},          # 请求头：告诉服务端发的是JSON格式
            method="POST",                                         # 指定用POST方法发送请求
        )
        # 发送请求 + 异常捕获
        try:                                                                         # try块（正常流程）
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # urlopen真正发出请求，设置超时时间，返回响应对象
                data = json.loads(response.read().decode("utf-8"))                   # 读取响应内容→解码成字符串→解析成Python字典存入data
        except urllib.error.HTTPError as exc:                                        # 第一个except（HTTP错误，比如404、500）
            body = exc.read().decode("utf-8", errors="replace")             # 读取错误响应体的内容
            raise RuntimeError(f"Ollama request failed with HTTP {exc.code}: {body}") from exc
                                                                                     # 包装成RuntimeError抛出，带上HTTP状态码和报错内容
        except urllib.error.URLError as exc:                                         # 第二个except（连不上服务，网络错误）
            raise RuntimeError(                                                      # 给出提示，告诉用户检查Ollama服务有没有启动、模型对不对
                "Could not reach Ollama.\n"
                "Make sure `ollama serve` is running and the model is available.\n"
                f"Host: {self.host}\n"                                               # 附带 host 和 model 信息方便排查
                f"Model: {self.model}"
            ) from exc                                                               # from exc：保留原始异常链，方便调试

        if data.get("error"):                                                        # HTTP成功了，但返回体里可能带了error字段，也要抛出
            raise RuntimeError(f"Ollama error: {data['error']}")
        return data.get("response", "")                                              # 从data里取出response（模型的回答），默认空字符串，返回给上层


# _normalize_versioned_base_url 标准化URL：内部函数，只在本文件内用
def _normalize_versioned_base_url(base_url):            # 自动给 base_url 补上 /v1，因为 OpenAI 风格的接口都在 /v1 路径下
    base = str(base_url).rstrip("/")                    # 先转成字符串，去掉末尾斜杠
    if not base.endswith("/v1"):                        # 如果结尾不是 /v1 就加上
        base += "/v1"
    return base


# _extract_openai_text 提取回答文本：从各种 OpenAI 兼容格式的返回 JSON 里，把回答文本抠出来
# 不同厂商返回格式不一样，这个函数挨个尝试
def _extract_openai_text(data):
    # 第一层尝试：有没有直接的 output_text 字段？有就直接返回
    if data.get("output_text"):
        return data["output_text"]
    # 第二层尝试：遍历 output 数组，每个 item 里找 content 数组，再找 text 字段 —— 这是 OpenAI 新 Responses API 的格式
    for item in data.get("output", []):
        for content in item.get("content", []):
            if isinstance(content, dict):
                text = content.get("text")
                if text:
                    return text
    # 第三层尝试：老版 Chat Completions 格式，找 choices[0].message.content
    choices = data.get("choices", [])
    if choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):       # content可能是字符串
            return content
        if isinstance(content, list):      # 也可能是数组，多模态返回时会是数组
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        return text
    # 第四层：都没找到，返回空字符串
    return ""


# _extract_openai_text_from_sse 流式 SSE 解析：解析 SSE（Server-Sent Events）流式返回的全部文本。
def _extract_openai_text_from_sse(body_text):
    last_response = None                            # 初始化变量，last_response存最后一个完整响应
    deltas = []                                     # deltas存每段增量文字碎片
    for line in body_text.splitlines():             # 按行切割整个返回文本，逐行处理
        line = line.strip()                         # 去掉每行首尾空白
        if not line.startswith("data:"):            # 不是 data: 开头的行直接跳过（SSE协议只有data行是数据）
            continue
        payload = line[len("data:"):].strip()       # 去掉 data: 前缀，拿到纯JSON内容
        if not payload or payload == "[DONE]":      # 空内容或[DONE]结束标记跳过
            continue
        # 尝试解析 JSON，解析失败就跳过这一行（容错）
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        event_type = event.get("type", "")              # 取出事件类型
        # 各类事件处理
        # delta 增量事件：类型是 response.output_text.delta，每来一小段文字就追加到 deltas 列表里，攒起来
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
            continue
        # done 完成事件：类型是 response.output_text.done，直接带完整文本，拿到就返回
        if event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text:
                return text
        # part 字段：有些接口用 part 返回内容，有文本就返回
        part = event.get("part")
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str) and text:
                return text
        # item 字段：有些接口返回 item 结构，复用前面的_extract_openai_text 提取
        item = event.get("item")
        if isinstance(item, dict):
            text = _extract_openai_text({"output": [item]})
            if text:
                return text
        # response 字段：完整响应对象，存下来并尝试提取文本
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            text = _extract_openai_text(response)
            if text:
                return text
        # 兜底提取：直接对整个事件对象尝试提取文本
        text = _extract_openai_text(event)
        if text:
            return text
    # 如果攒了一堆 delta 碎片，拼接成完整字符串返回
    if deltas:
        return "".join(deltas)
    # 如果有 last_response，从里面提取
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response)
    # 都没有，返回空字符串
    return ""


# _extract_openai_response_from_sse 流式解析升级版
# 逻辑基本一致，返回值是 (文本, 完整响应数据) 二元组，除了文本还把完整响应对象带回来，方便后面提取 token 用量、缓存信息等元数据
def _extract_openai_response_from_sse(body_text):
    last_response = None
    deltas = []
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            # 遇到 response.completed 事件时，同时返回文本和完整 response 对象
            if event.get("type") == "response.completed":
                text = _extract_openai_text(response)
                if text:
                    return text, response
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
        elif event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text:
                return text, last_response or {}
        else:
            text = _extract_openai_text(event)
            if text:
                return text, event
    if deltas:
        return "".join(deltas), last_response or {}
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response), last_response
    # 默认返回空文本和空字典
    return "", {}


# _extract_usage_cache_details 统一用量统计：把不同厂商乱七八糟的 token 用量字段名，统一成一套标准结构
# 输入 token：有的叫 input_tokens，有的叫 prompt_tokens
# 输出 token：有的叫 output_tokens，有的叫 completion_tokens
def _extract_usage_cache_details(data):
    # 把不同 OpenAI-compatible 返回里的 usage 字段整理成统一结构，
    # 让 runtime/trace/report 不需要关心 provider 细节。
    usage = data.get("usage") or {}                                                                 # 取出 usage 字典，没有就给空字典
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))                            # 输入 token，两个字段名都试一遍
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))                      # 输出 token，两个字段名都试一遍
    input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}   # 输入详情（缓存信息），两种字段名都试
    cached_tokens = int(input_details.get("cached_tokens") or 0)                                    # 从详情里取出缓存命中的token数，转成整数，默认 0
    # 返回统一结构的字典，包含：输入、输出、总计、缓存token数，以及是否命中缓存的布尔值
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": cached_tokens,
        "cache_hit": cached_tokens > 0,
    }


# OpenAICompatibleModelClient 核心类：兼容所有遵循 OpenAI Responses API 协议的大模型
# 包括：OpenAI 官方 GPT、DeepSeek、通义千问、以及各种第三方兼容接口
class OpenAICompatibleModelClient:
    def __init__(self, model, base_url, api_key, temperature, timeout):   # 初始化参数：模型名、基础地址、API 密钥、温度、超时
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)           # 调用前面的工具函数自动补全 /v1
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        # 当前只在明确支持 prompt cache 语义的后端上启用这条链路，避免对不支持的后端传一个“看起来统一、其实没意义”的伪参数。
        # 智能判断是否支持缓存：只有域名包含 openai.com 或 right.codes 才开启 prompt 缓存，其他兼容接口可能不支持这个参数，乱传会报错
        self.supports_prompt_cache = any(host in self.base_url for host in ("openai.com", "right.codes"))
        self.last_completion_metadata = {}                                # 元数据字典：存上次调用的 token 用量、缓存信息

    # complete 方法（超长核心方法）
    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None):
        """向 OpenAI-compatible `/responses` 接口发起一次模型调用。

        为什么存在：
        runtime 不应该知道 HTTP 细节、SSE 细节、usage 字段长什么样，
        更不应该自己去判断 prompt cache 参数要不要带。这个函数把这些后端
        细节都包起来，对上层暴露统一的 `complete()` 行为。

        输入 / 输出：
        - 输入：完整 prompt、最大输出 token，以及可选的 prompt 缓存 key、缓存保留时间参数
        - 输出：模型最终文本；同时把 usage / cached_tokens 等元数据写进
          `self.last_completion_metadata`

        在 agent 链路里的位置：
        它位于 `Pico.ask()` 的模型调用阶段，是稳定前缀缓存复用链路真正
        落到 provider API 的地方。
        """
        self.last_completion_metadata = {}              # 每次新调用前清空旧数据
        payload = {                                     # 组装请求体 payload，这是 OpenAI 新版 Responses API 的请求格式
            "model": self.model,                        # model：模型名称
            "input": [                                  # input：消息列表，每条消息有 role（角色）和 content（内容）
                {
                    "role": "user",
                    "content": [                        # content 是数组，里面是 type=input_text 的文本块
                        {
                            "type": "input_text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_output_tokens": max_new_tokens,        # max_output_tokens：最大输出 token 数
            "stream": False,                            # stream: False：先默认非流式，后面会自动检测实际返回是不是流式
        }
        if self.temperature is not None:                # 温度参数可选添加：温度值为 None 时不传，让服务端用默认值
            payload["temperature"] = self.temperature
        # runtime 传入的是“稳定前缀”的签名，而不是整段 prompt 的签名。
        # 这样缓存复用针对的是稳定段，不会因为动态 history 每轮变化而失效。
        # Prompt 缓存参数：只有确认支持缓存、且确实传了参数时，才加到请求体里，不支持的厂商就不带这两个参数，避免报错
        if self.supports_prompt_cache and prompt_cache_key:
            payload["prompt_cache_key"] = prompt_cache_key
        if self.supports_prompt_cache and prompt_cache_retention:
            payload["prompt_cache_retention"] = prompt_cache_retention
        # 构造请求头
        headers = {
            "Content-Type": "application/json",            # Content-Type：发的是 JSON
            "Accept": "application/json",                  # Accept：期望返回 JSON
            "User-Agent": OPENAI_COMPATIBLE_USER_AGENT,    # User-Agent：项目标识
        }
        if self.api_key:                                   # 有密钥就加 Authorization 请求头，Bearer 格式
            headers["Authorization"] = f"Bearer {self.api_key}"
        # 构造请求对象
        request = urllib.request.Request(
            self.base_url + "/responses",                  # 接口路径是 /responses（新版 API，不是老的 /chat/completions）
            data=json.dumps(payload).encode("utf-8"),      # payload 转 JSON 再转字节
            headers=headers,                               # 带上全部请求头
            method="POST",                                 # POST 方法
        )
        # 重试次数：最多3次
        attempts = 3
        # 重试循环 + 发送请求
        for attempt in range(attempts):                                        # 循环 3 次（0, 1, 2）
            try:                                                               # 正常请求流程
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")                # 读取响应体文本
                    headers = getattr(response, "headers", {}) or {}           # 拿到响应头
                    content_type = headers.get("Content-Type", "")             # 从响应头里取出 Content-Type，后面用来判断是不是流式返回
                break                                                          # 成功就 break 跳出循环
            except urllib.error.HTTPError as exc:                              # HTTP错误处理
                body = exc.read().decode("utf-8", errors="replace")   # 读取错误响应体
                if exc.code >= 500 and attempt < attempts - 1:                 # 5xx 服务器错误 + 还有重试次数 → 等待一段时间后重试
                    time.sleep(0.5 * (attempt + 1))                            # 等待时间：0.5×(第几次+1)，第一次等0.5s，第二次等1s，指数退避
                    continue
                raise RuntimeError(f"OpenAI-compatible request failed with HTTP {exc.code}: {body}") from exc
                                                                               # 不是 5xx 或重试用完了 → 抛出包装后的异常
            except (urllib.error.URLError, RemoteDisconnected) as exc:         # 网络错误处理：URL 错误或连接断开 → 同样重试机制
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(                                            # 重试用完抛出友好异常
                    "Could not reach the OpenAI-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        # 有些兼容后端返回普通 JSON，有些返回 SSE。
        # 这里两种都接住，并尽量统一抽取文本和 usage/cache 元数据。
        # 判断流式返回并处理
        # 两种情况判定为流式：① Content-Type 是 text/event-stream ② 正文以 data: 开头
        if content_type.startswith("text/event-stream") or body_text.lstrip().startswith("data:"):
            text, response_data = _extract_openai_response_from_sse(body_text)    # 调用前面的 SSE 解析函数，拿到文本和完整响应数据
            # 如果有响应数据，就把元数据存起来，包括缓存支持情况、缓存 key、token 用量统计
            if isinstance(response_data, dict) and response_data:
                # 这些元数据会一路传回 runtime，进入 trace 和 report，用来观察 prompt cache 是否真的命中。
                self.last_completion_metadata = {
                    "prompt_cache_supported": self.supports_prompt_cache,
                    "prompt_cache_key": prompt_cache_key,
                    "prompt_cache_retention": prompt_cache_retention,
                    **_extract_usage_cache_details(response_data),                # 字典解包，把用量统计的字段展开合并进去
                }
            if text:                                                              # 有文本就返回
                return text
            raise RuntimeError("OpenAI-compatible error: could not extract text from event stream response")   # 没提取到文本就报错

        # 普通 JSON 返回处理
        try:                                         # 尝试把返回体解析成 JSON
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:          # 解析失败抛出异常
            raise RuntimeError(
                "OpenAI-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):                        # HTTP 成功但返回体里有 error 字段，也要抛出
            raise RuntimeError(f"OpenAI-compatible error: {data['error']}")
        # 保存元数据 + 返回文本
        self.last_completion_metadata = {
            "prompt_cache_supported": self.supports_prompt_cache,
            "prompt_cache_key": prompt_cache_key,
            "prompt_cache_retention": prompt_cache_retention,
            **_extract_usage_cache_details(data),    # 把缓存信息和 token 用量都存进元数据字典
        }
        return _extract_openai_text(data)            # 调用提取函数从 JSON 里抠出回答文本，返回


# Anthropic 相关
# _extract_anthropic_text 提取 Claude 回答
def _extract_anthropic_text(data):
    # Claude 的返回格式：content 是一个数组，每个元素有 type 字段
    # 遍历 content 数组，找到 type=text 的项，取出里面的 text 返回
    for item in data.get("content", []):
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text:
                return text
    # 找不到返回空字符串
    return ""

# 专门对接 Claude 系列模型（Anthropic 公司的）
class AnthropicCompatibleModelClient:
    def __init__(self, model, base_url, api_key, temperature, timeout):   # 初始化参数，和OpenAI版基本一样
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.supports_prompt_cache = False                                # 区别：supports_prompt_cache = False，当前版本没接 Claude 的缓存
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None):
        # 为了保持统一接口，runtime 仍然会传缓存参数进来；
        # 这里只是显式丢弃，因为当前 Anthropic-compatible 路径没有接缓存复用。
        del prompt_cache_key, prompt_cache_retention                      # del 显式删除两个缓存参数，因为用不上，但为了接口统一还是得接收
        self.last_completion_metadata = {}                                # 清空元数据
        payload = {                                                       # 组装 Claude 格式请求体 payload
            "model": self.model,
            "messages": [                                                 # messages 数组，每条消息有 role 和 content
                {
                    "role": "user",
                    "content": [                                          # content 里 type=text 的文本块
                        {
                            "type": "text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_tokens": max_new_tokens,                                 # 最大 token 字段叫 max_tokens（OpenAI的叫 max_output_tokens）
            "stream": False,
        }
        if self.temperature is not None:                                  # 温度可选
            payload["temperature"] = self.temperature

        # Claude 专属请求头
        headers = {
            "Content-Type": "application/json",
            # 和OpenAI最大的区别在鉴权：不是 Authorization: Bearer xxx，而是 x-api-key: xxx
            "x-api-key": self.api_key,
            # 还必须带 anthropic-version 版本头，指定 API 版本号
            "anthropic-version": "2023-06-01",
        }

        # 构造请求
        request = urllib.request.Request(
            self.base_url + "/messages",                # Claude 的接口路径是 /messages，其他和 OpenAI 一样
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        # 重试次数：最多3次
        attempts = 3
        # 重试循环（和 OpenAI 版逻辑完全一样：3 次重试、5xx 退避重试、网络错误重试、友好异常提示）
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Anthropic-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    "Could not reach the Anthropic-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Anthropic-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"Anthropic-compatible error: {data['error']}")
        text = _extract_anthropic_text(data)
        if text:
            return text
        raise RuntimeError("Anthropic-compatible error: could not extract text from response")
