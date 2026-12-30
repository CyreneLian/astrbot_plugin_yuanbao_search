"""Let a dedicated LLM run Yuanbao search tools and summarize the findings.

The conversation model only sees the final summary through ``yuanbao_research``;
raw search results stay inside this isolated tool-calling loop.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

try:
    from astrbot.api import FunctionTool, ToolSet
except Exception:  # pragma: no cover - compatibility with older AstrBot builds
    from astrbot.core.agent.tool import FunctionTool, ToolSet

from astrbot.api.event import AstrMessageEvent

from .client import YuanbaoSearchClient, YuanbaoSearchError
from .tools import (
    _clamp_cnt,
    _normalize_freshness,
    _normalize_industry,
    _normalize_mode,
    _normalize_site,
)


@dataclass
class YuanbaoSearchTool(FunctionTool):
    client: YuanbaoSearchClient | None = field(repr=False, default=None)
    name: str = "yuanbao_search"
    description: str = (
        "使用腾讯元宝搜索进行实时联网搜索。适合查询最新事实、新闻、资讯、文档、资料检索和一般网页信息。"
        "当需要当前资料、网页信息、事实核验、产品信息或资料出处时调用本工具。"
    )
    parameters: dict = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "必填。搜索关键词或自然语言问题。",
                },
                "mode": {
                    "type": "integer",
                    "description": "可选。返回结果类型：0 公开网页信源（默认），1 优质权威垂直信源，2 混合结果。",
                },
                "site": {
                    "type": "string",
                    "description": "可选。指定网址搜索填单个域名如 zhihu.com；过滤用 exclude:域名1|域名2，最多五个域名。",
                },
                "cnt": {
                    "type": "integer",
                    "description": "可选。返回结果条数，可填 10、20、30、40、50，默认 10。",
                },
                "industry": {
                    "type": "string",
                    "description": "可选。垂直领域：gov 政府、news 新闻、acad 学术、finance 财经。",
                },
                "freshness": {
                    "type": "string",
                    "description": "可选。时效范围：d7 最近七天、m3 最近三月、y2 最近两年，或日期区间如 2026-08-20,2026-08-30。",
                },
                "full_content": {
                    "type": "boolean",
                    "description": "可选。是否返回更详细的正文摘要，默认 false（标准摘要约 800 字），true 返回动态摘要（约 2500 字）。",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "可选。单条摘要字数上限，0 表示不限制（默认）。",
                },
            },
            "required": ["query"],
        }
    )

    async def run(
        self,
        event: AstrMessageEvent,
        query: str,
        mode: int = 0,
        site: str = "",
        cnt: int = 10,
        industry: str = "",
        freshness: str = "",
        full_content: bool = False,
        max_chars: int = 0,
    ) -> str:
        _ = event
        query = str(query or "").strip()
        if not query:
            return "错误：query 不能为空。"
        if self.client is None:
            return "错误：元宝搜索客户端未初始化。"
        try:
            return await self.client.search(
                query,
                mode=_normalize_mode(mode),
                site=_normalize_site(site),
                cnt=_clamp_cnt(cnt),
                industry=_normalize_industry(industry),
                freshness=_normalize_freshness(freshness),
                full_content=bool(full_content),
                max_chars_per_item=max(0, int(max_chars or 0)),
            )
        except YuanbaoSearchError as exc:
            return f"错误：{exc}"


def _build_system_prompt() -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (
        "你是一个专门的联网检索与资料总结助手。你的任务是根据对话模型给出的检索需求，"
        "调用腾讯元宝搜索工具获取互联网信息，并把与需求相关的内容较详细、准确地总结后返回给对话模型。\n"
        f"当前时间：{now}（UTC+8）。\n"
        "工作规则：\n"
        "1. 必须使用提供的工具获取信息，禁止凭记忆编造。调用 yuanbao_search 进行搜索，query 用自然语言问题或关键词；"
        "不要把参数写进 query，而是按需使用工具参数：mode（0 网页信源/1 权威垂直信源/2 混合）、"
        "site（指定域名或 exclude:域名1|域名2）、cnt（10/20/30/40/50）、industry（gov/news/acad/finance）、"
        "freshness（如 d7/m3/y2 或日期区间）、full_content（需要更详细摘要时设为 true）、max_chars（单条字数上限，0 不限）。\n"
        "2. 不要发散到与需求无关的话题；根据实际需要搜索，避免无目的的重复搜索。"
        "信息不足时可以换关键词，或调整 mode、industry、freshness、full_content 后重试。\n"
        "3. 工具返回的是搜索结果与摘要而不是完整网页正文；如果摘要信息不足，可提高 full_content、增大 cnt 或换更精确的关键词再搜；"
        "如果仍找不到可靠信息，要在总结中明确说明未找到或信息不足。\n"
        "4. 最终回答只输出给对话模型看的总结，不要输出搜索过程、工具调用记录或无关的原始网页全文。\n"
        "5. 总结要求：用中文（除非需求要求其他语言）；较详细地转述相关内容，"
        "保留关键事实、数据、时间、人物、出处和链接；剔除广告、导航、重复和与问题无关的内容；"
        "分点组织，信息有冲突时说明分歧。\n"
        "6. 不要向用户提问，直接根据需求完成检索并总结。"
    )


def _coerce_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _build_assistant_tool_call_message(
    response: Any,
    names: list[str],
    args_list: list[Any],
    ids: list[str],
) -> dict[str, Any]:
    tool_calls = []
    extra_content = getattr(response, "tools_call_extra_content", None) or {}
    for index, name in enumerate(names):
        tool_call = {
            "id": ids[index],
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(
                    _coerce_tool_args(args_list[index] if index < len(args_list) else {}),
                    ensure_ascii=False,
                ),
            },
        }
        extra = extra_content.get(ids[index]) if isinstance(extra_content, dict) else None
        if extra:
            tool_call["extra_content"] = extra
        tool_calls.append(tool_call)
    return {
        "role": "assistant",
        "content": (getattr(response, "completion_text", "") or "").strip() or None,
        "tool_calls": tool_calls,
    }


async def _call_provider(provider: Any, **kwargs: Any) -> Any:
    """Call text_chat with tool_choice=required, falling back to auto if needed."""
    tool_choice = kwargs.pop("tool_choice", "auto")
    try:
        return await provider.text_chat(tool_choice=tool_choice, **kwargs)
    except Exception:
        if tool_choice == "auto":
            raise
        # Some third-party gateways reject tool_choice=required; retry with auto.
        return await provider.text_chat(tool_choice="auto", **kwargs)


async def run_research(
    provider: Any,
    tools: list[Any],
    event: Any,
    query: str,
    *,
    logger: Any = None,
    request_max_retries: int = 2,
) -> str:
    """Run a tool-calling loop with ``provider`` and return a summary."""
    try:
        max_attempts = max(1, int(request_max_retries))
    except (TypeError, ValueError):
        max_attempts = 2
    tool_map = {tool.name: tool for tool in tools}
    tool_set = ToolSet(tools)
    contexts: list[dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt()},
        {"role": "user", "content": f"联网检索需求：\n{query}"},
    ]

    last_text = ""
    round_index = 0

    while True:
        try:
            response = await _call_provider(
                provider,
                contexts=contexts,
                func_tool=tool_set,
                request_max_retries=max_attempts,
                tool_choice="required" if round_index == 0 else "auto",
            )
        except Exception as exc:
            if logger:
                logger.warning(f"元宝搜索联网模型调用失败: {type(exc).__name__}: {exc}")
            return f"错误：联网模型调用失败：{type(exc).__name__}: {exc}"

        round_index += 1

        if getattr(response, "role", "") == "err":
            return f"错误：联网模型返回错误：{getattr(response, 'completion_text', '') or '未知错误'}"

        names = list(getattr(response, "tools_call_name", None) or [])
        args_list = list(getattr(response, "tools_call_args", None) or [])
        ids = list(getattr(response, "tools_call_ids", None) or [])
        last_text = (getattr(response, "completion_text", "") or "").strip()

        if not names:
            if last_text:
                return last_text
            return "错误：联网模型没有返回任何内容。"

        while len(ids) < len(names):
            ids.append(f"call_{uuid.uuid4().hex[:12]}")

        contexts.append(
            _build_assistant_tool_call_message(response, names, args_list, ids)
        )

        for index, name in enumerate(names):
            if name not in tool_map:
                result_text = (
                    f"错误：未知工具 {name}。可用工具：{', '.join(tool_map)}。"
                )
            else:
                args = _coerce_tool_args(
                    args_list[index] if index < len(args_list) else {}
                )
                try:
                    result = await tool_map[name].run(event, **args)
                    result_text = "" if result is None else str(result)
                except TypeError as exc:
                    result_text = f"错误：工具 {name} 参数无效：{exc}"
                except Exception as exc:
                    if logger:
                        logger.warning(f"元宝搜索工具 {name} 执行失败: {exc}")
                    result_text = (
                        f"错误：工具 {name} 执行失败：{type(exc).__name__}: {exc}"
                    )

            contexts.append(
                {
                    "role": "tool",
                    "tool_call_id": ids[index],
                    "content": result_text,
                }
            )
