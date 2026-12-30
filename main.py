"""
AstrBot 元宝搜索插件 v2.0.0

功能描述：
- 基于腾讯云元宝搜索（wsa / SearchPro）接口的实时联网检索
- 支持公开网页信源、优质权威垂直信源、混合结果三种模式
- 支持站点定向/排除、垂直领域过滤、时效范围控制
- 摘要支持标准摘要与动态摘要两档，可按需截断控制总量
- 支持联网模型总结模式：由单独配置的联网模型调用搜索并把结果总结后返回
- 指令：元宝搜索
- 大模型工具：yuanbao_search（原始搜索）、yuanbao_research（联网模型总结）

作者: 往昔的涟漪
版本: 2.0.0
日期: 2026-12-30
"""

from __future__ import annotations

from typing import AsyncGenerator

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, register
from astrbot.core.message.message_event_result import MessageEventResult
from astrbot.core.star.filter.command import GreedyStr

from .client import YuanbaoSearchClient, YuanbaoSearchError
from .research import YuanbaoSearchTool, run_research
from .tools import (
    _clamp_cnt,
    _normalize_freshness,
    _normalize_industry,
    _normalize_mode,
    _normalize_site,
)



@register(
    "astrbot_plugin_yuanbao_search",
    "往昔的涟漪",
    "为 AstrBot 提供每月 2000次 的免费腾讯生态实时联网检索能力。支持网页信源、优质权威垂直信源、混合结果，并可按站点、垂直领域与时间范围精细过滤，可以让 Bot 在回答中获取实时外部信息。",
    "2.0.0",
    "https://github.com/CyreneLian/astrbot_plugin_yuanbao_search",
)
class YuanbaoSearchPlugin(Star):
    # 供 LLM 工具共享使用的客户端实例
    _shared_client: YuanbaoSearchClient | None = None

    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | dict | None = None,
    ) -> None:
        super().__init__(context)
        self.config = config or {}
        secret_id = str(self.config.get("secret_id", "")).strip()
        secret_key = str(self.config.get("secret_key", "")).strip()
        self.use_research_model = self._get_bool_config("use_research_model", False)
        self.research_model_provider_id = str(
            self.config.get("research_model_provider_id", "") or ""
        ).strip()
        self.research_request_max_retries = self._get_research_retry_config()
        self.client = YuanbaoSearchClient(
            secret_id=secret_id,
            secret_key=secret_key,
        )
        YuanbaoSearchPlugin._shared_client = self.client
        if secret_id and secret_key:
            logger.info(
                f"元宝搜索插件初始化完成，使用密钥 {self._mask(secret_id)}"
            )
        else:
            logger.warning(
                "元宝搜索插件未配置 SecretId/SecretKey，搜索功能将不可用。"
            )

        if self.use_research_model:
            # 联网模型总结模式：对话模型只看到 yuanbao_research。
            self.context.provider_manager.llm_tools.remove_func("yuanbao_search")
            logger.info(
                "元宝搜索联网模型总结模式已开启，已隐藏原始搜索工具，仅注册 yuanbao_research。"
            )
        else:
            self.context.provider_manager.llm_tools.remove_func("yuanbao_research")

    @classmethod
    def get_shared_client(cls) -> YuanbaoSearchClient | None:
        return cls._shared_client

    @staticmethod
    def _mask(secret: str) -> str:
        """脱敏显示密钥，避免日志泄露完整凭据。"""
        if not secret or len(secret) < 8:
            return "***"
        return f"{secret[:4]}...{secret[-4:]}"

    def _get_research_retry_config(self) -> int:
        value = self.config.get("research_request_max_retries", 2)
        try:
            attempts = int(value)
        except (TypeError, ValueError):
            return 2
        return max(1, attempts)

    def _get_bool_config(self, key: str, default: bool) -> bool:
        value = self.config.get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on", "启用", "开启"}
        return bool(value)

    async def terminate(self) -> None:
        for name in ("yuanbao_search", "yuanbao_research"):
            self.context.provider_manager.llm_tools.remove_func(name)
        YuanbaoSearchPlugin._shared_client = None
        logger.info("元宝搜索插件已停止。")

    @filter.llm_tool(name="yuanbao_search")
    async def yuanbao_search(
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
        """使用腾讯元宝搜索进行实时联网搜索。适合查询最新事实、新闻、资讯、文档、资料检索和一般网页信息。当用户需要当前资料、网页信息、事实核验、产品信息或资料出处时优先调用本工具。

        Args:
            query(string): 必填。搜索关键词或自然语言问题。
            mode(int, optional): 返回结果类型。0 公开网页信源结果（默认），1 优质权威垂直信源结果，2 混合结果。
            site(string, optional): 指定网址搜索或过滤。指定搜索填单个域名如 zhihu.com；过滤用 exclude:域名1|域名2，最多五个域名。
            cnt(int, optional): 返回结果条数，可填 10、20、30、40、50，默认 10。
            industry(string, optional): 垂直领域搜索，可填 gov 政府、news 新闻、acad 学术、finance 财经。
            freshness(string, optional): 搜索时效范围，可填 d7 最近七天、m3 最近三月、y2 最近两年，或具体日期区间如 2026-08-20,2026-08-30。
            full_content(boolean, optional): 是否返回更详细的正文摘要。默认 false 返回标准摘要约 800 字；设为 true 返回动态摘要约 2000 字，含更完整的细节。摘要不够用时再开启。
            max_chars(int, optional): 单条结果的摘要字数上限，0 表示不限制（默认）。注意接口本身单条摘要上限约 2500 字，本参数只能做截断不能突破接口上限；需要更多内容时请提高 cnt 拿更多结果，或用更精确的关键词重新搜索。
        """
        _ = event
        query = str(query or "").strip()
        if not query:
            return "错误：query 不能为空。"

        client = self.get_shared_client()
        if client is None:
            return "错误：元宝搜索客户端未初始化，请重载插件。"

        try:
            return await client.search(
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

    @filter.command(
        "元宝搜索",
        alias={"元宝", "yuanbao", "元宝搜"},
        desc="元宝搜索：腾讯生态实时联网搜索。",
    )
    async def search_command(
        self,
        event: AstrMessageEvent,
        query: GreedyStr,
    ) -> AsyncGenerator[MessageEventResult | None, None]:
        """元宝搜索：腾讯生态实时联网搜索。

        Args:
            event: 消息事件上下文。
            query: 搜索关键词，支持以 key=value 形式附加 mode/cnt/industry/freshness/site 参数。

        Yields:
            搜索结果文本或用法说明。
        """
        query = query.strip()
        if not query:
            yield event.plain_result(self._usage_text())
            return

        parts = query.split()
        action = parts[0].lower() if parts else ""

        if action in {"help", "帮助", "用法"}:
            yield event.plain_result(self._usage_text())
            return

        options: dict = {}
        keyword_parts: list[str] = []
        for token in parts[1:]:
            if token.startswith("mode="):
                options["mode"] = _normalize_mode(token[5:])
            elif token.startswith("cnt="):
                options["cnt"] = _clamp_cnt(token[4:])
            elif token.startswith("industry="):
                options["industry"] = _normalize_industry(token[9:])
            elif token.startswith("freshness="):
                options["freshness"] = _normalize_freshness(token[10:])
            elif token.startswith("site="):
                options["site"] = _normalize_site(token[5:])
            else:
                keyword_parts.append(token)

        keyword = " ".join(keyword_parts).strip() or query

        if self.use_research_model:
            result = await self._research(
                event,
                self._build_research_query(keyword, options),
            )
            yield event.plain_result(result)
            return

        try:
            result = await self.client.search(
                keyword,
                mode=options.get("mode"),
                site=options.get("site", ""),
                cnt=options.get("cnt", 10),
                industry=options.get("industry", ""),
                freshness=options.get("freshness", ""),
            )
        except YuanbaoSearchError as exc:
            yield event.plain_result(f"元宝搜索失败：{exc}")
            return
        yield event.plain_result(result)

    @staticmethod
    def _build_research_query(keyword: str, options: dict) -> str:
        lines = [f"请联网搜索并详细总结以下内容：{keyword}"]
        requirements = []
        if options.get("mode") is not None:
            requirements.append(f"mode={options['mode']}")
        if options.get("site"):
            requirements.append(f"site={options['site']}")
        if options.get("cnt"):
            requirements.append(f"cnt={options['cnt']}")
        if options.get("industry"):
            requirements.append(f"industry={options['industry']}")
        if options.get("freshness"):
            requirements.append(f"freshness={options['freshness']}")
        if requirements:
            lines.append("检索要求：" + "；".join(requirements))
        lines.append("请使用 yuanbao_search 工具按上述要求检索，并给出较详细的总结。")
        return "\n".join(lines)

    async def _resolve_research_provider(self, event: AstrMessageEvent):
        provider_id = self.research_model_provider_id
        if provider_id:
            provider = self.context.get_provider_by_id(provider_id)
            if provider is None:
                logger.warning(
                    f"元宝搜索联网模型 Provider 未找到：{provider_id}，请检查插件设置。"
                )
                return None
        else:
            umo = getattr(event, "unified_msg_origin", None)
            provider = None
            getter = getattr(self.context, "get_using_provider_async", None)
            if getter is not None:
                try:
                    provider = await getter(umo=umo)
                except Exception as exc:
                    logger.warning(f"元宝搜索获取当前对话模型失败：{exc}")
            if provider is None:
                try:
                    provider = self.context.get_using_provider(umo=umo)
                except Exception:
                    provider = None
            if provider is None:
                logger.warning(
                    "元宝搜索未配置联网模型，且无法获取当前对话模型。"
                )
                return None
        if not callable(getattr(provider, "text_chat", None)):
            logger.warning(
                f"元宝搜索所选的联网模型不是可用的对话模型：{provider_id or type(provider).__name__}"
            )
            return None
        return provider

    async def _research(self, event: AstrMessageEvent, query: str) -> str:
        provider = await self._resolve_research_provider(event)
        if provider is None:
            return (
                "错误：未找到可用的联网模型。请在插件设置中检查“联网模型”配置，"
                "并确认对应模型已启用。"
            )
        tools = [YuanbaoSearchTool(client=self.client)]
        return await run_research(
            provider,
            tools,
            event,
            query,
            logger=logger,
            request_max_retries=self.research_request_max_retries,
        )

    @filter.llm_tool(name="yuanbao_research")
    async def yuanbao_research(
        self,
        event: AstrMessageEvent,
        query: str,
    ):
        """通过专门的联网检索模型使用腾讯元宝搜索进行实时联网搜索并返回总结。当需要查询最新信息、核实事实、了解陌生主题、查找资料或网页内容时调用本工具。只需在 query 中写明你想搜索或想了解的内容：工具会交给专门的联网模型，由它按需调用元宝搜索工具检索，并把与问题相关的内容较详细地总结后返回给你。本工具返回的是总结而不是大量原始搜索结果，不会挤占对话上下文。请尽量把完整问题一次说清楚，不要拆成很多次琐碎调用。

        Args:
            query(string): 必填。你想搜索或了解的问题/内容。
        """
        query = (query or "").strip()
        if not query:
            return "错误：query 不能为空。"
        return await self._research(event, query)

    def _usage_text(self) -> str:
        text = """🔍 元宝搜索插件帮助
━━━━━━━━━━━━
🌸 核心指令：
• 元宝搜索 <关键词> - 搜索并返回带摘要的结果
• 元宝搜索 帮助 - 查看此菜单

💡 可选参数（跟在关键词后，顺序不限）：
• mode 0/1/2 - 网页信源/权威信源/混合
• cnt 10/20/30/40/50 - 结果条数，默认 10
• industry gov/news/acad/finance
  - 政府/新闻/学术/财经
• freshness d7/m3/y2 - 时效范围
  也可用 2026-08-20,2026-08-30
• site 域名 - 只搜指定站点
  如 site=zhihu.com
• site exclude:域名1|域名2 - 排除站点
  最多 5 个
• full_content true - 更详细摘要（约2500字）
• max_chars 数字 - 单条摘要字数上限，0 不限

📝 示例：
元宝搜索 崩坏星穹铁道 4.6 版本
元宝搜索 今日AI新闻 mode=2 cnt=20
  industry=news freshness=d7
元宝搜索 昔涟 剧情解析 site=zhihu.com
元宝搜索 编程教程 full_content=true

📌 其他别名：/元宝、/元宝搜、/yuanbao
"""
        if self.use_research_model:
            text += "\n🧠 当前已开启联网模型总结模式：搜索指令和工具都会由联网模型检索并总结后返回。\n"
        return text
