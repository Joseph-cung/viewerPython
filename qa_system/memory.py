"""对话记忆层：把「上一问单快照」升级为多轮对话历史。

为什么需要它（2026-12-09 架构升级）：
旧实现只记「上一问的口径快照」，且只在取反/没听懂时才把快照送进模型。
于是「2000年以后建的桥」→「其中混凝土的是哪些」这种**追加条件**的追问，
规则层把本句当独立问题解析，历史条件被整个丢掉，答成全库 1076 座。

Agent 的意图理解必须吃三样东西：当前问题 + 完整对话历史 + 数据库字段/值域。
本模块负责其中的"历史"：每一轮记下 用户问题 / 解析出的查询计划 / 执行结果摘要，
渲染成给模型看的文本块，并控制长度（只保留最近 N 轮）。

纯数据结构，无 IO、无模型调用，可单测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 只保留最近几轮：够覆盖「追问链」，又不让 prompt 膨胀拖慢推理
MAX_TURNS = 6
# 每轮结果摘要里最多带几个桥名样本（让模型知道"这些桥"具体是什么）
MAX_SAMPLES = 5


@dataclass
class Turn:
    """一轮完整对话：问了什么 → 查了什么 → 查到什么。"""

    question: str
    plan_text: str = ""          # plan.describe()：本轮实际生效的查询口径
    intent: str = ""             # count/list/group/detail/navigation...
    snapshot: dict[str, Any] | None = None  # 结构化快照（规则承接仍要用）
    total: int | None = None     # 命中总行数（未截断的真实总数）
    samples: list[str] = field(default_factory=list)  # 结果里的桥名样本
    route: str = ""              # rules/llm/clarify/...

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "plan_text": self.plan_text,
            "intent": self.intent,
            "snapshot": self.snapshot,
            "total": self.total,
            "samples": list(self.samples),
            "route": self.route,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Turn":
        return cls(
            question=str(data.get("question") or ""),
            plan_text=str(data.get("plan_text") or ""),
            intent=str(data.get("intent") or ""),
            snapshot=data.get("snapshot"),
            total=data.get("total"),
            samples=[str(s) for s in (data.get("samples") or [])],
            route=str(data.get("route") or ""),
        )


@dataclass
class Conversation:
    """一个会话的对话历史。网页端按 session_id 持久化，命令行直接持有。"""

    turns: list[Turn] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.turns)

    def add(self, turn: Turn) -> None:
        """追加一轮；非查询类意图（身份自述/闲聊/反问）不记入历史。"""
        if not turn.question:
            return
        if turn.intent in {"identity", "explain", "read_only", "out_of_scope", "need_bridge", "need_topic"}:
            return
        self.turns.append(turn)
        if len(self.turns) > MAX_TURNS:
            self.turns = self.turns[-MAX_TURNS:]

    def last_snapshot(self) -> dict[str, Any] | None:
        """最近一轮的结构化快照（规则层机械承接「显示全部」「那XX呢」仍要用）。"""
        for turn in reversed(self.turns):
            if turn.snapshot:
                return turn.snapshot
        return None

    def clear(self) -> None:
        self.turns.clear()

    def to_list(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self.turns]

    @classmethod
    def from_list(cls, data: Any) -> "Conversation":
        if not isinstance(data, list):
            return cls()
        turns = []
        for item in data:
            if isinstance(item, dict):
                try:
                    turns.append(Turn.from_dict(item))
                except Exception:  # noqa: BLE001 - 脏数据直接跳过，不能让记忆层崩掉问答
                    continue
        return cls(turns=turns[-MAX_TURNS:])

    def render(self) -> str:
        """渲染成给模型看的历史文本块；无历史返回空串。"""
        if not self.turns:
            return ""
        lines = ["【对话历史】（用户可能在本轮问题里追加/修改/取反历史条件）"]
        for i, turn in enumerate(self.turns, 1):
            lines.append(f"第{i}轮 问：{turn.question}")
            if turn.plan_text:
                lines.append(f"      查：{turn.plan_text}")
            bits: list[str] = []
            if turn.total is not None:
                bits.append(f"共 {turn.total} 座")
            if turn.samples:
                bits.append("示例：" + "、".join(turn.samples[:MAX_SAMPLES]))
            if bits:
                lines.append("      结果：" + "；".join(bits))
        return "\n".join(lines) + "\n"
