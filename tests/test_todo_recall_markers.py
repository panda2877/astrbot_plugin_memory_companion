"""待办 / 代办类问句必须被当作显式记忆请求。

回归背景：通过 ``/external/v1/remember`` 写入的 todo / promise 类记忆会落在
``self_timeline`` 槽，而该槽要 mention 出来依赖 ``explicit_memory=True``。
若「待办 / 代办 / todo」不在显式记忆标记表里，用户问「我现在有哪些待办」会被判成
``tone``，注入文本只剩一句抽象占位。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    from .package_bootstrap import bootstrap_package
except ImportError:
    from package_bootstrap import bootstrap_package

ROOT = bootstrap_package()

from astrbot_plugin_memory_companion.core.models import (
    EntityRef,
    MemoryRecord,
    SearchResult,
    SessionContext,
)
from astrbot_plugin_memory_companion.core.retrieval import RetrievalEngine
from astrbot_plugin_memory_companion.core.service import MemoryCompanionService
from astrbot_plugin_memory_companion.core.time_intent import parse_time_intent
from astrbot_plugin_memory_companion.core.turn_signal import analyze_turn_signal


class TodoRecallMarkerTests(unittest.TestCase):
    def make_service(self) -> MemoryCompanionService:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        service = MemoryCompanionService(
            context=None,
            config={},
            plugin_root=ROOT,
            data_dir=Path(temp_dir.name),
        )
        self.addCleanup(service.close)
        return service

    def make_ctx(self, message_text: str) -> SessionContext:
        return SessionContext(
            session_id="qq:FriendMessage:u1",
            scope="private",
            platform="qq",
            user_id="u1",
            bot_id="bot-1",
            message_text=message_text,
        )

    @staticmethod
    def todo_memory() -> MemoryRecord:
        return MemoryRecord(
            id="todo-1",
            memory_type="promise",
            subject=EntityRef.bot_self("bot-1", "轻语"),
            scope="private",
            session_id="qq:FriendMessage:u1",
            visibility="bot_self",
            reality_level="bot_action",
            lifecycle="stable_memory",
            content="用户之前提到的待办：周五前提交报销单。",
            confidence=0.9,
            tags=["todo", "open_loop"],
        )

    def test_message_requests_memory_context_accepts_todo_queries(self) -> None:
        service = self.make_service()
        queries = (
            "我现在有哪些待办",
            "我手头还有什么代办",
            "帮我看看我的待办事项",
            "我的任务清单有什么",
            "what are my todos",
            "show my to-do list",
        )
        for query in queries:
            with self.subTest(query=query):
                self.assertTrue(service._message_requests_memory_context(query))

        self.assertFalse(service._message_requests_memory_context("你好呀"))

    def test_looks_like_contextual_recall_query_accepts_todo_questions(self) -> None:
        for query in ("我现在有哪些待办", "我还有代办吗", "待办事项有什么"):
            with self.subTest(query=query):
                self.assertTrue(RetrievalEngine._looks_like_contextual_recall_query(query))

        self.assertFalse(RetrievalEngine._looks_like_contextual_recall_query("你好呀"))

    def test_todo_question_mentions_self_timeline_todo_memory(self) -> None:
        service = self.make_service()
        memory = self.todo_memory()
        item = SearchResult(memory=memory, score=1.0, reason="test")

        todo_ctx = self.make_ctx("我现在有哪些待办")
        todo_time_intent = parse_time_intent(todo_ctx.message_text)
        todo_decision = service._memory_route_decision(
            todo_ctx,
            analyze_turn_signal(todo_ctx.message_text),
            todo_time_intent,
        )
        expression, reason = service._memory_expression_decision(
            todo_ctx,
            memory,
            item,
            "self_timeline",
            todo_decision,
            todo_time_intent,
        )
        self.assertEqual("mention", expression)
        self.assertEqual("explicit_self_memory_requested", reason)

        # 同一份待办记忆在普通闲聊里仍应保持背景态，避免过度暴露。
        chat_ctx = self.make_ctx("我们聊点什么吧")
        chat_time_intent = parse_time_intent(chat_ctx.message_text)
        chat_decision = service._memory_route_decision(
            chat_ctx,
            analyze_turn_signal(chat_ctx.message_text),
            chat_time_intent,
        )
        chat_expression, chat_reason = service._memory_expression_decision(
            chat_ctx,
            memory,
            item,
            "self_timeline",
            chat_decision,
            chat_time_intent,
        )
        self.assertEqual("tone", chat_expression)
        self.assertEqual("self_timeline_background", chat_reason)


if __name__ == "__main__":
    unittest.main()
