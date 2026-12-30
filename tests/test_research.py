import os
import sys
import unittest
from dataclasses import dataclass, field
from typing import Any

PLUGINS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PLUGINS_DIR not in sys.path:
    sys.path.insert(0, PLUGINS_DIR)

from astrbot.api import FunctionTool
from astrbot_plugin_yuanbao_search.research import run_research


class FakeResponse:
    def __init__(
        self,
        *,
        text="",
        names=None,
        args=None,
        ids=None,
        role="assistant",
    ):
        self.role = role
        self.completion_text = text
        self.tools_call_name = names or []
        self.tools_call_args = args or []
        self.tools_call_ids = ids or []
        self.tools_call_extra_content = {}


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def text_chat(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.responses[0], Exception):
            raise self.responses.pop(0)
        return self.responses.pop(0)


@dataclass
class FakeTool(FunctionTool):
    result: Any = "raw search result"
    calls: list = field(default_factory=list)
    name: str = "yuanbao_search"
    description: str = "fake tool"
    parameters: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    async def run(self, event, **kwargs):
        self.calls.append(kwargs)
        return self.result


class ResearchLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_tool_call_then_summary(self):
        tool = FakeTool(name="yuanbao_search", result="RAW_RESULTS_SHOULD_NOT_LEAK")
        provider = FakeProvider(
            [
                FakeResponse(
                    names=["yuanbao_search"],
                    args=[{"query": "今天新闻", "cnt": 10}],
                    ids=["call_1"],
                ),
                FakeResponse(text="这是整理后的详细总结。"),
            ]
        )

        result = await run_research(provider, [tool], object(), "今天有什么新闻")

        self.assertEqual(result, "这是整理后的详细总结。")
        self.assertEqual(tool.calls, [{"query": "今天新闻", "cnt": 10}])
        self.assertEqual(provider.calls[0]["tool_choice"], "required")
        self.assertEqual(provider.calls[1]["tool_choice"], "auto")
        tool_message = provider.calls[1]["contexts"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["tool_call_id"], "call_1")
        self.assertIn("RAW_RESULTS_SHOULD_NOT_LEAK", tool_message["content"])
        assistant_message = provider.calls[1]["contexts"][-2]
        self.assertEqual(
            assistant_message["tool_calls"][0]["function"]["name"], "yuanbao_search"
        )

    async def test_required_tool_choice_falls_back_to_auto(self):
        tool = FakeTool(name="yuanbao_search")
        provider = FakeProvider(
            [
                ValueError("tool_choice required unsupported"),
                FakeResponse(
                    names=["yuanbao_search"],
                    args=[{"query": "q"}],
                    ids=["call_1"],
                ),
                FakeResponse(text="总结"),
            ]
        )

        result = await run_research(provider, [tool], object(), "q")

        self.assertEqual(result, "总结")
        self.assertEqual(provider.calls[0]["tool_choice"], "required")
        self.assertEqual(provider.calls[1]["tool_choice"], "auto")

    async def test_long_tool_result_is_not_truncated(self):
        long_result = "x" * 20000
        tool = FakeTool(name="yuanbao_search", result=long_result)
        provider = FakeProvider(
            [
                FakeResponse(names=["yuanbao_search"], args=[{"query": "q"}], ids=["c1"]),
                FakeResponse(text="总结"),
            ]
        )

        await run_research(provider, [tool], object(), "q")

        content = provider.calls[1]["contexts"][-1]["content"]
        self.assertEqual(content, long_result)

    async def test_more_than_twelve_tool_calls_are_allowed(self):
        tool = FakeTool(name="yuanbao_search")
        responses = [
            FakeResponse(
                names=["yuanbao_search"], args=[{"query": f"q{i}"}], ids=[f"c{i}"]
            )
            for i in range(15)
        ]
        responses.append(FakeResponse(text="总结"))
        provider = FakeProvider(responses)

        result = await run_research(provider, [tool], object(), "q")

        self.assertEqual(result, "总结")
        self.assertEqual(len(tool.calls), 15)

    async def test_unknown_tool_returns_error_to_model(self):
        tool = FakeTool(name="yuanbao_search")
        provider = FakeProvider(
            [
                FakeResponse(names=["no_such_tool"], args=[{}], ids=["c1"]),
                FakeResponse(text="总结"),
            ]
        )

        result = await run_research(provider, [tool], object(), "q")

        self.assertEqual(result, "总结")
        content = provider.calls[1]["contexts"][-1]["content"]
        self.assertIn("未知工具", content)

    async def test_provider_error_response_is_reported(self):
        tool = FakeTool(name="yuanbao_search")
        provider = FakeProvider([FakeResponse(role="err", text="upstream failed")])

        result = await run_research(provider, [tool], object(), "q")

        self.assertIn("upstream failed", result)

    async def test_request_max_retries_is_forwarded(self):
        tool = FakeTool(name="yuanbao_search")
        provider = FakeProvider(
            [
                FakeResponse(names=["yuanbao_search"], args=[{}], ids=["c1"]),
                FakeResponse(text="总结"),
            ]
        )

        result = await run_research(
            provider, [tool], object(), "q", request_max_retries=4
        )

        self.assertEqual(result, "总结")
        self.assertEqual(provider.calls[0]["request_max_retries"], 4)
        self.assertEqual(provider.calls[1]["request_max_retries"], 4)

    async def test_non_positive_request_max_retries_is_clamped_to_one(self):
        tool = FakeTool(name="yuanbao_search")
        provider = FakeProvider(
            [
                FakeResponse(names=["yuanbao_search"], args=[{}], ids=["c1"]),
                FakeResponse(text="总结"),
            ]
        )

        await run_research(provider, [tool], object(), "q", request_max_retries=0)

        self.assertEqual(provider.calls[0]["request_max_retries"], 1)

    async def test_invalid_request_max_retries_falls_back_to_two(self):
        tool = FakeTool(name="yuanbao_search")
        provider = FakeProvider(
            [
                FakeResponse(names=["yuanbao_search"], args=[{}], ids=["c1"]),
                FakeResponse(text="总结"),
            ]
        )

        await run_research(
            provider, [tool], object(), "q", request_max_retries="bad"
        )

        self.assertEqual(provider.calls[0]["request_max_retries"], 2)


if __name__ == "__main__":
    unittest.main()
