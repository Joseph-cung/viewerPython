"""命令行入口与会话管理。"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

from .config import Config
from .db import (
    ColumnInfo,
    Roles,
    build_index,
    connect,
    detect_roles,
    fetch_important_managers,
    fetch_rows,
    introspect,
    load_index,
    save_index,
)
from .demo import create_demo_session
from .engine import run_query
from .llm import agent_plan, chat_reply, fallback, fallback_unknown, reflect_program, replan
from .llm import _to_plan as _llm_to_plan
from .llm import _validate_output as _llm_validate
from .memory import Conversation, Turn
from .nlp import NEED_TOPIC_REPLY, is_related, ordinal_nav, parse, snapshot
from .program import execute_program

# 规则和模型都没听懂时的反问，不再返回「没有找到符合条件的桥梁」
RETRY_UNSURE_REPLY = (
    "没太理解这个问题。请换个说法，例如"
    "「有问题的桥梁有多少个」「按乡镇统计异常桥梁」「鸭婆桥的坐标」。"
)

# 命中这些 label 说明问句已经锁定了具体实体，查不到就是真没有，
# 不需要再拿给模型重试
_LOCK_LABELS = ("桥梁名称", "桥梁编号", "区域=", "地区=", "城市=", "管理人员=", "村=")


def _locked_entity(plan) -> bool:
    if plan.manager:
        return True
    return any(any(key in f.label for key in _LOCK_LABELS) for f in plan.filters)


# 机械承接：语义无歧义、不需要理解历史就能确定怎么做的追问。
# 这类问题保持确定性规则路径，送模型只会增加延迟和出错面。
_MECHANICAL_RE = re.compile(
    r"^\s*(?:显示全部|全部显示|列出全部|全部列出|全都要看|还有吗|还有没有|继续|下一页|再列)\s*[?？]?\s*$"
)


# 复合统计信号：问题需要「查多个数再算」时，即使没有对话历史也要走 Agent
# 通道（规则层只会单计划，占比/之差/之和这类问题它永远答不了）。
_COMPOSITE_RE = re.compile(
    r"占比|比例|百分之|几分之|之差|之和|总和|合计|平均|分别|相比|相差|差多少|差几"
    r"|多多少|少多少|多几|少几|加起来|加在一起|相加|加总|倍"
    r"|比.{0,14}(?:多|少|大|小)"
    # TOP-N / 排名类（「管桥最多的两人是谁」规则层只会裸查全库）
    r"|最多|最少|最大|最小|前[一二三四五六七八九十\d]+\s*[个名位]|排名|排行|top\d*|谁(?:管理|负责|管)的桥最|谁的桥最"
)


def _is_mechanical_followup(question: str) -> bool:
    """判断是否纯机械承接（「显示全部」这类），这类不需要 Agent 重新理解。"""
    return bool(_MECHANICAL_RE.match(question or ""))


# 明确指向历史结果集的信号：出现这些词说明本轮是在上一轮结果上继续筛，
# 必须让 Agent 带着历史理解，光看本句字面必然答错（「其中混凝土的」查成全库）。
_HISTORY_REF_RE = re.compile(
    r"其中|这里面?|这些|它们|上面|刚才|上述|那批|里面|当中|之中"
    r"|^那.{1,14}呢[?？]?$"          # 「那石拱桥呢」：省略主语换/加条件
    r"|^.{1,14}的呢[?？]?$"           # 「混凝土的呢」
    r"|非(?!常|凡)|不是|不属于|除了|以外"  # 取反类
)


def _needs_history(question: str, plan) -> bool:
    """本轮是否依赖对话历史。

    只有带指代/追加/取反信号的追问才交给 Agent；独立新问题（「醴陵市的桥梁有哪些」
    「各乡镇的隐患程度分布」）保持规则层结果——模型判断"是否与历史相关"并不可靠，
    让它接管会把无关的历史条件混进来（实测把年份条件带进了独立问题）。
    """
    q = (question or "").strip()
    if not q:
        return False
    if _HISTORY_REF_RE.search(q):
        return True
    # 规则层没解析出任何条件（裸计划）且问句有实义词：可能是省略式追问
    from .nlp import _unconsumed_words

    if plan.intent in {"list", "count"} and not plan.filters and plan.problem is None \
            and plan.anomaly is None and plan.review is None and not plan.manager \
            and not plan.group_by and len(_unconsumed_words(q)) >= 2:
        return True
    return False


def format_error(exc: Exception) -> str:
    if isinstance(exc, UnicodeDecodeError) and exc.object:
        return exc.object.decode("gbk", errors="replace").strip()
    return str(exc).strip()


@dataclass
class Session:
    conn: Any
    cfg: Config
    columns: list[ColumnInfo]
    roles: Roles
    index: dict[str, Any]
    dialect: str
    # 多轮上下文：上一问的口径/实体快照，供「那醴陵市呢」「它呢」承接。
    # 网页端每个请求新建 Session，由 web.py 按 session_id 存取并传入。
    context: dict[str, Any] | None = None
    # 最近一次列表回答的桥名顺序，供「导航到第3个桥」承接
    last_list: list[str] | None = None
    # 对话历史（Agent 意图理解的输入之一）：每轮记 问题/查询计划/结果摘要。
    # 规则层的单快照承接解决不了「其中混凝土的是哪些」这类追加条件追问，
    # 必须让模型看到完整历史才能得出真实意图。
    history: Conversation | None = None

    def resolve(self, question: str, context: dict[str, Any] | None = None,
                history: Conversation | None = None) -> dict:
        """解析 + 执行，含 Agent 意图理解、质检重规划、多轮承接与可见标记。

        命令行的 ask、网页的 /api/ask 都必须走这一条路径，
        否则「模型兜底」只在一处生效，另一处仍然是纯 SQL。
        context / history 不传时使用 Session 自己的记忆（命令行长会话）。
        """
        started = time.perf_counter()
        ctx = context if context is not None else self.context
        hist = history if history is not None else (self.history or Conversation())
        self.history = hist
        ord_flag, ord_val = ordinal_nav(question, self.last_list)
        if ord_flag == 1:
            question = ord_val
        plan = parse(question, self.cfg, self.roles, self.index, context=ctx)
        if ord_flag == 2:
            # 有序数但承接不到：没有列表记忆，或序数超出记录范围
            if self.last_list:
                hint = (
                    f"只能承接最近一次列表的前 1~{len(self.last_list)} 座桥梁。\n"
                    f"如需更多，请先追问「显示全部」，再说「导航到第N座」。"
                )
            else:
                hint = "请先列出桥梁（例如「醴陵市的桥梁有哪些」），再说「导航到第N座」。"
            return {
                "answer": hint,
                "navigation": None,
                "suggestions": [],
                "sql": "",
                "params": [],
                "plan": plan.describe(),
                "rows": [],
                "model_used": False,
                "model_attempted": plan.model_attempted,
                "model_elapsed": round(plan.model_elapsed, 3),
                "model_error": plan.model_error,
                "route": "clarify",
                "elapsed": round(time.perf_counter() - started, 3),
                "notes": list(plan.notes),
                "context": self.context,
                "last_list": self.last_list,
                "history": hist.to_list(),
                "qc_used": False,
            }
        # -------------------------------------------------------------------
        # Agent 主通道：只要有对话历史且本轮不是纯机械承接，就让模型基于
        # 「问题 + 完整历史 + schema 值域」重新给出完整计划。
        #
        # 为什么不能只靠规则承接：规则只会「把上一问快照搬过来」，遇到
        # 「其中混凝土的是哪些」这种追加条件，本句被当独立问题解析，
        # 历史条件整个丢掉 → 答成全库。追加/替换/取反/收窄的组合无穷无尽，
        # 只有让模型看到完整历史才能得出真实意图。
        #
        # 机械承接（「显示全部」「还有吗」「导航到第N座」）保持确定性路径：
        # 它们语义无歧义，送模型只会增加延迟和出错面。
        # -------------------------------------------------------------------
        agent_used = False
        if (
            self.cfg.llm_enabled
            and ord_flag != 1
            and plan.intent not in {"identity", "explain", "read_only", "navigation"}
            and not _is_mechanical_followup(question)
            # 开闸条件（三选一）：① 有历史且本轮是追问；② 复合统计信号
            # （规则层只会单计划，占比/之差它答不了）；③ 规则裸计划
            # （没听懂，Agent 带值域卡重新理解，防止裸查全库抢答）
            and (
                _needs_history(question, plan)
                or _COMPOSITE_RE.search(question or "")
            )
        ):
            ap = agent_plan(question, hist, self.cfg, self.roles, self.index)
            plan.model_attempted = plan.model_attempted or ap.attempted
            plan.model_elapsed += ap.elapsed
            if ap.error:
                plan.model_error = ap.error
            if ap.used and ap.program is not None and not ap.program.single_query:
                # 多步程序（占比/之差/之和/分别统计）：独立执行路径 + ReAct，
                # 不进主流程（主流程的 run_query / fallback 只服务单计划）
                return self._resolve_program(question, ap, hist, started)
            if ap.used and ap.plan is not None:
                ap.plan.model_attempted = plan.model_attempted
                ap.plan.model_elapsed = plan.model_elapsed
                ap.plan.model_error = plan.model_error
                plan = ap.plan
                agent_used = True

        result = run_query(self.conn, plan, self.cfg, self.roles, dialect=self.dialect)
        model_used = agent_used or "由本地模型辅助理解" in "；".join(plan.notes)

        # -------------------------------------------------------------------
        # 质检层（ReAct-lite）：Agent 给出的计划查出 0 行时，先别急着回「没找到」。
        # 多条件叠加最容易过严（年份+材料+隐患程度一起上），带着执行反馈让模型
        # 判断是条件过严/字段选错，还是库里确实没有。只重规划一次，避免延迟翻倍。
        # -------------------------------------------------------------------
        qc_used = False
        if (
            agent_used
            and not result["rows"]
            and self.cfg.llm_enabled
            and plan.intent in {"count", "list", "group"}
            and not plan.empty_hint
        ):
            feedback = (
                f"按条件「{plan.describe(include_intent=False) or '无'}」查询，"
                "结果为空（0 行）。请判断是条件叠加过严、字段选错，还是确实没有数据。"
            )
            rp = replan(question, hist, plan.describe(), feedback, self.cfg, self.roles, self.index)
            plan.model_attempted = plan.model_attempted or rp.attempted
            plan.model_elapsed += rp.elapsed
            if rp.error:
                plan.model_error = rp.error
            if rp.used and rp.plan is not None:
                candidate = run_query(self.conn, rp.plan, self.cfg, self.roles, dialect=self.dialect)
                rp.plan.model_attempted = plan.model_attempted
                rp.plan.model_elapsed = plan.model_elapsed
                rp.plan.model_error = plan.model_error
                # 重规划有结果才采纳；仍然为空说明确实没有，保留原计划如实告知
                if candidate["rows"]:
                    plan, result = rp.plan, candidate
                    qc_used = True
                else:
                    plan.notes.append("质检复核：按该条件确实没有数据")

        # 规则给出了空结果、又没锁定任何实体、也不是「已知为空」（如地名不存在）：
        # 说明它很可能没听懂，按最初的设计交给大模型再理解一次。
        # identity（身份自述）是特判文本、天然没有数据行，必须排除，
        # 否则会被误当成「没听懂」强行送进模型。
        if (
            not model_used
            and not result["rows"]
            and self.cfg.llm_enabled
            and plan.intent not in {"out_of_scope", "explain", "identity", "read_only", "need_bridge", "need_topic", "phone_owner"}
            and not plan.empty_hint
            # problem 口径空结果是已知的 hiddenLevel 数据缺口（有固定说明话术），
            # 不是"没听懂"，不进模型重试
            and plan.problem is None
            and not _locked_entity(plan)
        ):
            retry = fallback(question, plan, self.cfg, self.roles, self.index, force=True)
            plan.model_attempted = plan.model_attempted or retry.attempted
            plan.model_elapsed += retry.elapsed
            if retry.error:
                plan.model_error = retry.error
            if retry.used and retry.program is not None and not retry.program.single_query:
                # 兜底模型认为这是复合统计（占比/之差…）：转程序执行路径
                return self._resolve_program(question, retry, hist, started)
            if retry.used and retry.plan is not None:
                candidate = run_query(self.conn, retry.plan, self.cfg, self.roles, dialect=self.dialect)
                retry.plan.model_attempted = plan.model_attempted
                retry.plan.model_elapsed = plan.model_elapsed
                retry.plan.model_error = plan.model_error
                plan, model_used = retry.plan, True
                result = candidate if candidate["rows"] else {**result, "answer": RETRY_UNSURE_REPLY}

        # 与桥梁无关的普通问答：交给大模型自由回答（意图分类已由规则+模型完成），
        # 模型不可用时才退回拒答话术。桥梁统计数字永远不进大模型，由 SQL 计算。
        chat_used = False
        if plan.intent == "out_of_scope" and not model_used and self.cfg.llm_enabled:
            # 范围外先送意图识别（prompt 带字段字典）：「荒废的桥梁」这类新问法
            # 模型能对照字典映射到是否废弃等标准字段；问句不含领域词的纯闲聊
            # 才直接进自由问答，不多花一次模型调用
            if is_related(question, self.index):
                retry = fallback_unknown(question, self.cfg, self.roles, self.index)
                plan.model_attempted = plan.model_attempted or retry.attempted
                plan.model_elapsed += retry.elapsed
                if retry.error:
                    plan.model_error = retry.error
                if retry.used and retry.plan is not None:
                    candidate = run_query(self.conn, retry.plan, self.cfg, self.roles, dialect=self.dialect)
                    retry.plan.model_attempted = plan.model_attempted
                    retry.plan.model_elapsed = plan.model_elapsed
                    retry.plan.model_error = plan.model_error
                    plan, model_used = retry.plan, True
                    result = candidate
            if not model_used:
                cr = chat_reply(question, self.cfg)
            if cr.attempted:
                plan.model_attempted = True
                plan.model_elapsed += float(cr.elapsed or 0.0)
                if cr.error:
                    plan.model_error = plan.model_error or cr.error
            if cr.used and cr.answer:
                result = {
                    **result,
                    "answer": cr.answer,
                    "sql": "",
                    "params": [],
                    "plan": "大模型自由问答",
                }
                chat_used = True

        if chat_used:
            route = "chat"
        elif qc_used:
            route = "qc"
        elif model_used:
            route = "llm"
        elif plan.intent == "identity":
            route = "identity"
        elif plan.intent == "read_only":
            route = "read_only"
        elif plan.intent in {"need_bridge", "need_topic"} or result["answer"] == RETRY_UNSURE_REPLY:
            route = "clarify"
        elif plan.intent == "out_of_scope":
            route = "out_of_scope"
        else:
            route = "rules"

        parts: list[str] = []
        if model_used:
            detail = plan.describe(include_intent=False)
            parts.append(f"（大模型理解：{detail or '未能提取出条件'}）")
        elif route == "clarify" and plan.model_attempted:
            parts.append("（大模型已尝试，但未能确定统计条件）")
        parts.append(result["answer"])
        # 说清楚了却查不到，多半是这个口径的字段在本地库里为空，
        # 不解释的话用户只会觉得「系统坏了」
        if plan.problem and not result["rows"]:
            parts.append(
                "说明：「有问题/隐患」口径依赖隐患等级字段（hiddenLevel），"
                "本地库这一列是空的，所以恒为 0。"
            )

        # 更新会话记忆：只记真正的查询类意图（身份/口径说明/反问不清空记忆）
        new_ctx = snapshot(plan)
        if new_ctx is not None:
            self.context = new_ctx

        # -------------------------------------------------------------------
        # 写入对话历史：这一轮问了什么、实际按什么条件查的、查到了多少。
        # 下一轮的 Agent 意图理解靠它判断「其中混凝土的」是在追加条件。
        # 结果摘要要带真实总数和桥名样本，模型才知道"这些桥"指的是哪一批。
        # -------------------------------------------------------------------
        turn_total: int | None = None
        turn_samples: list[str] = []
        if result["rows"]:
            cols = result["columns"]
            if plan.intent == "count":
                turn_total = int(result["rows"][0][0] or 0)
            elif "total_count" in cols:
                try:
                    turn_total = int(result["rows"][0][cols.index("total_count")] or 0)
                except (ValueError, IndexError, TypeError):
                    turn_total = len(result["rows"])
            else:
                turn_total = len(result["rows"])
            name_key = next((k for k in ("name", "bridge_name", "title") if k in cols), None)
            if name_key:
                ni = cols.index(name_key)
                turn_samples = [
                    str(r[ni]).split(" ")[0] for r in result["rows"][:5] if str(r[ni]).strip()
                ]
        hist.add(Turn(
            question=question,
            plan_text=plan.describe(include_intent=False),
            intent=plan.intent,
            snapshot=new_ctx,
            total=turn_total,
            samples=turn_samples,
            route=route,
        ))

        # 导航意图：从查询结果提取坐标，供前端渲染「导航」按钮（腾讯地图 URI）
        navigation = None
        if plan.intent == "navigation" and result["rows"]:
            item = dict(zip(result["columns"], result["rows"][0]))
            m = re.search(
                r"POINT\s*Z?\s*\(\s*([\-\d.]+)\s+([\-\d.]+)",
                str(item.get("coordinate") or ""),
                re.I,
            )
            if m:
                name = str(item.get("bridge_name") or item.get("name") or item.get("title") or "").strip()
                addr = str(item.get("address") or "").strip()
                navigation = {
                    "lng": float(m.group(1)),
                    "lat": float(m.group(2)),
                    "name": name or "目标桥梁",
                    "addr": addr,
                }

        # 记录最近一次列表的桥名顺序（序数导航用）
        if plan.intent == "list" and result["rows"] and "name" in result["columns"]:
            ni = result["columns"].index("name")
            self.last_list = [str(r[ni]) for r in result["rows"]]

        # 智能引导：按当前问题推荐最相关的追问（具体问题文本，点击即发）
        suggestions: list[str] = []
        if plan.intent in {"detail", "navigation"} and result["rows"] and plan.intent == "detail":
            item = dict(zip(result["columns"], result["rows"][0]))
            bname = str(item.get("bridge_name") or item.get("name") or item.get("title") or "").strip()
            bname = bname.split(" ")[0]
            if bname and bname != "-":
                suggestions.append(f"导航到{bname}")
        elif plan.intent in {"count", "list"} and result["rows"]:
            scope = None
            for f in plan.filters:
                if f.label.startswith(("地区=", "区域=", "城市=")):
                    scope = f.label.split("=", 1)[1]
                    break
            if scope:
                suggestions.append(f"{scope}需要修复的桥梁有多少座")
            if plan.intent == "list" and len(result["rows"]) >= plan.limit:
                suggestions.append("显示全部")

        return {
            "answer": "\n".join(parts),
            "navigation": navigation,
            "suggestions": suggestions,
            "sql": result["sql"],
            "params": result["params"],
            "plan": result["plan"],
            "rows": result["rows"],
            "model_used": model_used,
            "model_attempted": plan.model_attempted,
            "model_elapsed": round(plan.model_elapsed, 3),
            "model_error": plan.model_error,
            "route": route,
            "elapsed": round(time.perf_counter() - started, 3),
            "notes": [n for n in plan.notes if n != "由本地模型辅助理解"],
            "context": new_ctx,
            "last_list": self.last_list,
            "history": hist.to_list(),
            "qc_used": qc_used,
        }

    # -------------------------------------------------------------------
    # 多步程序执行路径（ReAct 落地）：复合统计（占比/之差/之和/分别统计）
    # 由模型输出步骤程序，本方法逐步执行并做两层质检：
    #   ① 执行失败（校验不过/步骤报错/除零）→ 带反馈重新生成程序（一次）；
    #   ② 执行成功后 reflect 自检（模型验证结果是否回答了问题）→
    #      不通过则带反馈重新生成（一次）。
    # 每层只重试一次：两层都失败则如实告知，绝不带错误结果糊弄。
    # -------------------------------------------------------------------
    def _resolve_program(self, question: str, ap, hist: Conversation, started: float) -> dict:
        prex = execute_program(
            ap.program, self.conn, self.cfg, self.roles, self.dialect,
            _llm_to_plan, _llm_validate, index=self.index,
        )
        total_elapsed = ap.elapsed
        replanned = False

        def _retry_program(feedback: str) -> None:
            nonlocal prex, total_elapsed, replanned
            rp = replan(question, hist, prex.program_text or ap.program.describe(),
                        feedback, self.cfg, self.roles, self.index)
            total_elapsed += rp.elapsed
            if rp.error:
                prex.error = prex.error or rp.error
            if rp.program is not None:
                candidate = execute_program(
                    rp.program, self.conn, self.cfg, self.roles, self.dialect,
                    _llm_to_plan, _llm_validate, index=self.index,
                )
                if candidate.ok:
                    prex, replanned = candidate, True
                else:
                    prex.error = candidate.error or prex.error

        # ① 执行失败 → 带反馈重生成一次
        if not prex.ok:
            _retry_program(f"程序执行失败：{prex.error}")

        # ② reflect 自检：结果是否真正回答了问题（只对成功的结果做）
        if prex.ok:
            summary = "；".join(f"{k}={v}" for k, v in prex.values.items())
            ok, fb = reflect_program(question, prex.program_text, summary, self.cfg)
            if not ok:
                _retry_program(f"自检发现结果可能答非所问：{fb}")

        notes: list[str] = ["多步计算程序"]
        if replanned:
            notes.append("质检后重新生成程序")

        # 历史写入：程序轮记程序摘要；快照取最后一个查询步（供后续规则承接追问）
        new_ctx = None
        query_steps = [s for s in ap.program.steps if hasattr(s, "plan")]
        if prex.ok and query_steps:
            try:
                last_plan = _llm_to_plan(query_steps[-1].plan, self.cfg, self.roles, self.index)
                if last_plan is not None:
                    last_plan.raw = question
                    new_ctx = snapshot(last_plan)
            except Exception:  # noqa: BLE001 - 快照失败不影响回答
                new_ctx = None
        if new_ctx is not None:
            self.context = new_ctx
        final_value = None
        if prex.ok and prex.values:
            last_val = list(prex.values.values())[-1]
            final_value = last_val if isinstance(last_val, (int, float)) else None

        if prex.ok:
            answer = prex.answer
            route = "program"
        else:
            answer = (
                "这个问题需要多步计算，我暂时没能给出可靠结果"
                f"（{prex.error or '未能生成可执行的程序'}）。\n"
                "可以换个问法，例如先问「需要重建的桥梁有多少座」再追问「占比是多少」。"
            )
            route = "clarify"

        hist.add(Turn(
            question=question,
            plan_text=prex.program_text if prex.ok else "（程序执行失败）",
            intent="program",
            snapshot=new_ctx,
            total=int(final_value) if final_value is not None and float(final_value).is_integer() else None,
            route=route,
        ))

        return {
            "answer": answer,
            "navigation": None,
            "suggestions": [],
            "sql": "",
            "params": [],
            "plan": prex.program_text if prex.ok else "（程序执行失败）",
            "rows": [],
            "model_used": True,
            "model_attempted": True,
            "model_elapsed": round(total_elapsed, 3),
            "model_error": "" if prex.ok else (prex.error or ""),
            "route": route,
            "elapsed": round(time.perf_counter() - started, 3),
            "notes": notes,
            "context": new_ctx,
            "last_list": self.last_list,
            "history": hist.to_list(),
            "qc_used": replanned,
        }

    def ask(self, question: str, verbose: bool = False) -> str:
        data = self.resolve(question)
        parts: list[str] = [data["answer"]]
        if verbose:
            parts.append("")
            parts.append(f"理解：{data['plan']}")
            parts.append(f"SQL：  {data['sql']}")
            parts.append(f"参数： {data['params']}")
            if data["model_used"]:
                parse_label = "大模型兜底"
            elif data["route"] == "chat":
                parse_label = "大模型自由问答"
            elif data["route"] == "identity":
                parse_label = "身份自述"
            else:
                parse_label = "正则规则"
            parts.append(f"解析： {parse_label}")
        if data["notes"]:
            parts.append("提示：" + "；".join(data["notes"]))
        return "\n".join(parts)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def open_db_session(cfg: Config) -> Session:
    conn = connect(cfg)
    try:
        columns = introspect(conn, cfg)
        roles = detect_roles(columns, cfg)
        index = load_index(cfg) or build_index([], columns, roles, cfg)
        return Session(conn, cfg, columns, roles, index, "postgres")
    except Exception:
        conn.close()
        raise


def open_demo_session(cfg: Config) -> Session:
    conn, demo_cfg, columns, roles, index, dialect = create_demo_session(cfg)
    return Session(conn, demo_cfg, columns, roles, index, dialect)


def train(session: Session) -> str:
    if session.dialect != "postgres":
        return "演示模式已内置训练索引，无需重新训练。"
    column_names, rows = fetch_rows(session.conn, session.cfg)
    columns = [ColumnInfo(name, "") for name in column_names]
    index = build_index(rows, columns, session.roles, session.cfg)
    managers = index.setdefault("managers", [])
    for manager in fetch_important_managers(session.conn, session.cfg):
        if manager not in managers:
            managers.append(manager)
    path = save_index(index, session.cfg)
    session.index = index
    return (
        f"训练完成：读取 project_code='{session.cfg.project_code}' 的 {len(rows)} 条记录，\n"
        f"收录桥梁名称 {len(index['names'])} 个、编号 {len(index['codes'])} 个、区域 {len(index['regions'])} 个、管护人 {len(managers)} 个。\n"
        f"索引文件：{path}"
    )


HELP = """可用命令：
  help            显示本帮助
  schema          查看识别到的字段角色
  train           从数据库重新读取 NCQL 数据并训练索引
  demo            切换到离线演示数据
  db              切换回数据库模式
  sql             显示/隐藏 SQL 细节
  quit / exit     退出

直接输入中文问题即可，例如：查出来有问题的桥梁有哪些"""


def interactive(session: Session, demo_session: Session | None, verbose: bool) -> None:
    print("NCQL 桥梁问答系统。输入 help 查看用法。")
    current = session
    source = "db"
    while True:
        try:
            question = input(f"[{source}] 问> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        cmd = question.lower()
        if cmd in {"quit", "exit", "q"}:
            break
        if cmd == "help":
            print(HELP)
            continue
        if cmd == "sql":
            verbose = not verbose
            print(f"SQL 细节：{'开' if verbose else '关'}")
            continue
        if cmd == "schema":
            print(current.roles.describe())
            continue
        if cmd == "train":
            print(train(current))
            continue
        if cmd == "demo":
            if demo_session is None:
                demo_session = open_demo_session(session.cfg)
            current, source = demo_session, "demo"
            print("已切换到离线演示数据（3 条样例）。")
            continue
        if cmd == "db":
            current, source = session, "db"
            print("已切换到数据库模式。")
            continue
        try:
            print(current.ask(question, verbose=verbose))
        except Exception as exc:
            print("查询失败：" + format_error(exc))
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NCQL 桥梁问答系统")
    parser.add_argument("command", nargs="?", default="chat", help="chat/ask/demo/schema/train/serve/config")
    parser.add_argument("question", nargs="*", help="要询问的中文问题")
    parser.add_argument("--port", type=int, default=8000, help="Web 服务端口（serve 命令）")
    parser.add_argument("--host", default="0.0.0.0", help="Web 服务绑定地址（默认 0.0.0.0，允许局域网访问）")
    parser.add_argument("-v", "--verbose", action="store_true", help="显示解析结果与 SQL")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.from_env()
    command = args.command.lower()
    question = " ".join(args.question)

    if command == "config":
        from . import semantics

        print(cfg.summary())
        print(f"语义层:   {semantics.describe()}")
        print(f"缓存目录: {cfg.cache_dir}")

        # 数据库连通性：直接给结论，省得去网页上点一下才发现连不上
        try:
            from .db import connect

            conn = connect(cfg)
            conn.close()
            print("数据库:   在线")
        except Exception as exc:
            print(f"数据库:   离线 —— {format_error(exc)[:70]}")

        if cfg.llm_enabled:
            from .llm import probe

            ok = probe(cfg)
            print(f"模型:     {'在线' if ok else '离线（自动降级为纯规则模式）'}")
        else:
            print("模型:     —（未启用）")
        return 0

    if command == "serve":
        from .web import local_ips, serve

        urls = [f"http://127.0.0.1:{args.port}"]
        urls += [f"http://{ip}:{args.port}" for ip in local_ips()]
        print("网页问答服务已启动，可通过以下地址访问（Ctrl+C 停止）：")
        for url in urls:
            print(f"  {url}")
        serve(cfg, port=args.port, host=args.host)
        return 0

    if command == "demo":
        session = open_demo_session(cfg)
        if question:
            print(session.ask(question, verbose=args.verbose))
            session.close()
            return 0
        interactive(session, None, args.verbose)
        session.close()
        return 0

    try:
        session = open_db_session(cfg)
    except Exception as exc:
        print("无法连接数据库：" + format_error(exc), file=sys.stderr)
        print("可先运行演示模式：python main.py demo \"查出来有问题的桥梁有哪些\"", file=sys.stderr)
        print("连接配置可用环境变量 QA_HOST / QA_PORT / QA_DB / QA_USER / QA_PASSWORD 覆盖。", file=sys.stderr)
        return 2

    try:
        if command == "schema":
            print(session.roles.describe())
            return 0
        if command == "train":
            print(train(session))
            return 0
        if question:
            print(session.ask(question, verbose=args.verbose))
            return 0
        interactive(session, None, args.verbose)
        return 0
    finally:
        session.close()
