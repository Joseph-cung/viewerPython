"""Agent 多轮对话回归：验证「问题 + 对话历史 + schema」得出真实意图。

为什么单独一个文件：tests/check.py 验证的是 parse() 单轮解析，
而 Agent 架构的核心是**跨轮意图理解**（「其中混凝土的是哪些」必须继承上一问的
年份条件），这条链路只有走 Session.resolve + 对话历史才能测到。

用法：
    python tests/check_agent.py          记忆层 + Agent 通道（需要 vLLM 在线）
    python tests/check_agent.py --no-llm 只验证记忆层与机械承接（不需要模型）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from qa_system.config import Config
from qa_system.db import Roles, load_index
from qa_system.llm import agent_plan
from qa_system.memory import Conversation, Turn

USE_LLM = "--no-llm" not in sys.argv

# 多轮场景：每轮期望计划里必须出现的条件（子串匹配）
# 历史统一为「2000年以后建的桥」，本轮考察是否正确继承/追加/替换/忽略历史。
SCENARIOS = [
    # 追加条件：必须带上历史年份条件
    ("其中混凝土的是哪些", ["结构材料=钢筋混凝土", "2000"]),
    ("这里面有问题的呢", ["有问题", "2000"]),
    ("那石拱桥呢", ["拱桥", "2000"]),
    # 追加第二个条件：历史已经有两个条件
    ("其中隐患程度严重的呢", ["严重缺损", "2000"]),
]

# 独立新问题：不应被历史污染
INDEPENDENT = [
    ("醴陵市的桥梁有哪些", ["醴陵市"]),
]


def mock_roles() -> Roles:
    return Roles(
        name_column="title", code_column="code", problem_column=None, problem_type="expr",
        problem_expr="FALSE", review_column="review", coordinate_column="center",
        anomaly_expr="(fields ? 'insarImage')", region_column="address", city_column=None,
        time_column="created_at", json_column="fields",
        name_expr="COALESCE((fields ->> 'bridgeName'), split_part(title::text, ' ', 1))",
        code_expr="COALESCE(code::text, (fields ->> 'bridgeCode'))",
    )


def check_memory() -> tuple[int, int]:
    """记忆层单测：渲染、轮数上限、非查询意图不入史。"""
    passed = failed = 0
    conv = Conversation()
    conv.add(Turn(question="2000年以后建的桥", plan_text="建成年份晚于2000", intent="count", total=712))
    ok = len(conv) == 1 and "2000年以后建的桥" in conv.render() and "712" in conv.render()
    print(f"  [{'OK' if ok else 'FAIL'}] 记忆层渲染含问题/条件/总数")
    passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)

    # 身份/闲聊类不记入历史
    conv.add(Turn(question="你是谁", intent="identity"))
    ok = len(conv) == 1
    print(f"  [{'OK' if ok else 'FAIL'}] 非查询意图不写入历史")
    passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)

    # 轮数上限
    for i in range(20):
        conv.add(Turn(question=f"问题{i}", plan_text="x", intent="count"))
    ok = len(conv) <= 6
    print(f"  [{'OK' if ok else 'FAIL'}] 历史轮数受上限约束（{len(conv)} 轮）")
    passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)

    # 序列化往返
    restored = Conversation.from_list(conv.to_list())
    ok = len(restored) == len(conv) and restored.turns[-1].question == conv.turns[-1].question
    print(f"  [{'OK' if ok else 'FAIL'}] 历史序列化往返一致")
    passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)
    return passed, failed


def check_agent(cfg: Config, roles: Roles, idx: dict) -> tuple[int, int]:
    passed = failed = 0
    base_history = Conversation()
    base_history.add(Turn(
        question="2000年以后建的桥",
        plan_text="建成年份晚于2000",
        intent="count",
        total=712,
        samples=["光明桥", "红旗桥"],
    ))
    for question, expected in SCENARIOS:
        r = agent_plan(question, base_history, cfg, roles, idx)
        text = r.plan.describe() if (r.used and r.plan) else ""
        missing = [e for e in expected if e not in text]
        ok = r.used and not missing
        print(f"  [{'OK' if ok else 'FAIL'}] {question} -> {text or r.error}")
        if missing:
            print(f"        缺少条件：{missing}")
        passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)

    for question, expected in INDEPENDENT:
        r = agent_plan(question, base_history, cfg, roles, idx)
        text = r.plan.describe() if (r.used and r.plan) else ""
        ok = r.used and all(e in text for e in expected) and "2000" not in text
        print(f"  [{'OK' if ok else 'FAIL'}] 独立新问题不被历史污染：{question} -> {text or r.error}")
        passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)
    return passed, failed


def main() -> int:
    cfg = Config.from_env()
    roles = mock_roles()
    idx = load_index(cfg) or {}

    total_pass = total_fail = 0
    print("\n=== 记忆层 ===")
    p, f = check_memory()
    total_pass, total_fail = total_pass + p, total_fail + f

    if USE_LLM:
        print("\n=== Agent 多轮意图理解（需要 vLLM 在线）===")
        p, f = check_agent(cfg, roles, idx)
        total_pass, total_fail = total_pass + p, total_fail + f
    else:
        print("\n（--no-llm：跳过 Agent 通道验证）")

    print("\n" + "=" * 60)
    print(f"通过 {total_pass} 项，失败 {total_fail} 项")
    print("=" * 60)
    return 1 if total_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
