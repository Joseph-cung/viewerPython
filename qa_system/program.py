"""步骤程序（Program IR）：把「一个问题 = 查询 + 计算 + 组装」形式化。

为什么需要它（2026-12-09 架构升级）：
旧协议是「一个问题 = 一个查询计划」，覆盖不了复合统计——「需要重建的桥占比」
要 除法、「张三和李四管的桥差多少」要 减法、「异常和正常加起来多少」要 加法。
按问答形态加字段（ratio / multi_entities / …）就是穷举，之差之和一来立刻打脸。

正确的抽象：模型输出**步骤程序**（唯一协议），代码逐步执行：

    step = query(标准计划JSON)   -- 白名单校验 → SQL → 数字
         | compute(算术表达式)   -- AST 白名单求值，只允许 步骤引用 + 四则运算
         | present(话术模板)     -- 占位符回填步骤结果

防幻觉边界不变：模型永远不产生数字（SQL 出数、算术代码算数、模板只给话术）；
query 步走与单计划完全相同的白名单管线；compute 用 ast 白名单求值，
表达式里除步骤引用外只允许数字和四则运算，其余一律拒绝。

单步程序（绝大多数问题）退化为现有 QueryPlan 通道，延迟不变。
"""

from __future__ import annotations

import ast
import operator as _op
from dataclasses import dataclass, field
from typing import Any

# query 步允许的意图：count/group 的结果可参与算术；单步程序例外（可直接是
# list/detail，走现有回答格式化通道）
_ARITH_INTENTS = {"count", "group"}
MAX_STEPS = 6


@dataclass
class QueryStep:
    """一次数据库查询：plan 是与单计划协议完全相同的 JSON。"""

    id: str
    plan: dict[str, Any]

    def describe(self) -> str:
        intent = self.plan.get("intent", "count")
        bits = []
        for key, label in (
            ("remedy_plan", "处置方案"),
            ("hidden_degree", "隐患程度"),
            ("material", "结构材料"),
            ("structure_type", "结构类型"),
            ("remedy_progress", "整治进度"),
            ("district", "区县"),
            ("township", "乡镇"),
            ("village", "村"),
            ("manager", "管护人"),
        ):
            if self.plan.get(key):
                bits.append(f"{label}={self.plan[key]}")
        if self.plan.get("problem"):
            bits.append("有问题" if self.plan["problem"] == "problem" else "无问题")
        if self.plan.get("anomaly") is True:
            bits.append("异常")
        elif self.plan.get("anomaly") is False:
            bits.append("正常")
        return f"{self.id}: {'/'.join(bits) or '全量'}（{intent}）"


@dataclass
class ComputeStep:
    """一次算术：表达式只允许前序步骤引用 + 四则运算 + 数字。"""

    id: str
    expr: str
    fmt: str = "number"  # number | percent

    def describe(self) -> str:
        return f"{self.id}: = {self.expr}"


@dataclass
class PresentStep:
    """话术模板：{步骤id} 占位符由代码回填，模型不给数字。"""

    template: str

    def describe(self) -> str:  # noqa: D102
        return f"话术：{self.template}"


@dataclass
class Program:
    """一个问题的完整执行程序。"""

    steps: list[Any] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def single_query(self) -> bool:
        """单步纯查询程序：退化为现有 QueryPlan 通道。"""
        return len(self.steps) == 1 and isinstance(self.steps[0], QueryStep)

    def describe(self) -> str:
        return "；".join(s.describe() for s in self.steps)


# ---------------------------------------------------------------------------
# 解析：模型 JSON → Program。只做结构归一，合法性校验交给 validate()。
# ---------------------------------------------------------------------------

def parse_program(data: Any) -> Program | None:
    """从模型输出解析步骤程序；结构不合法返回 None（调用方可回退单计划协议）。"""
    if not isinstance(data, dict):
        return None
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return None
    if len(raw_steps) > MAX_STEPS:
        return None
    steps: list[Any] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            return None
        sid = str(item.get("id") or "").strip()
        stype = str(item.get("type") or "").strip()
        if stype == "query" and sid and isinstance(item.get("plan"), dict):
            steps.append(QueryStep(id=sid, plan=item["plan"]))
        elif stype == "compute" and sid and isinstance(item.get("expr"), str):
            fmt = str(item.get("format") or "number")
            steps.append(ComputeStep(id=sid, expr=item["expr"], fmt=fmt if fmt in {"number", "percent"} else "number"))
        elif stype == "present" and isinstance(item.get("template"), str):
            steps.append(PresentStep(template=item["template"]))
        else:
            return None
    return Program(steps=steps)


# ---------------------------------------------------------------------------
# 校验：确定性代码不信任模型输出。
# ---------------------------------------------------------------------------

_ID_RE_PREFIX = "s"
import re as _re

_ID_OK = _re.compile(r"^s\d+$")


def validate_program(prog: Program, validate_plan) -> list[str]:
    """程序级校验。validate_plan 是 llm._validate_output（单计划校验器），注入避免循环依赖。

    规则：
    - id 必须形如 s1/s2/… 且唯一；
    - query 步的 plan 过单计划白名单校验；多步程序中 query 步只允许 count/group；
    - compute 表达式只能引用**前序**数值步骤（无环天然成立），语法必须过 AST 白名单；
    - present 模板引用的步骤必须存在。
    """
    errors: list[str] = []
    seen: dict[str, str] = {}
    numeric: dict[str, str] = {}
    for idx, step in enumerate(prog.steps, 1):
        if isinstance(step, PresentStep):
            seen[step.id if hasattr(step, "id") else f"present{idx}"] = "present"
            for ref in _re.findall(r"\{(s\d+)\}", step.template):
                if ref not in seen:
                    errors.append(f"话术引用了不存在的步骤 {{{ref}}}")
            continue
        if not _ID_OK.match(step.id):
            errors.append(f"第 {idx} 步 id「{step.id}」必须形如 s1、s2…")
            continue
        if step.id in seen:
            errors.append(f"步骤 id {step.id} 重复")
            continue
        if isinstance(step, QueryStep):
            seen[step.id] = "query"
            plan_errors = validate_plan(step.plan)
            for e in plan_errors:
                errors.append(f"{step.id} 的查询计划：{e}")
            if len(prog.steps) > 1 and step.plan.get("intent") not in _ARITH_INTENTS:
                errors.append(
                    f"{step.id} 是多步程序中的查询，intent 只能是 count/group（list/detail 不参与算术）"
                )
            numeric[step.id] = "count" if step.plan.get("intent") == "count" else "group"
        elif isinstance(step, ComputeStep):
            seen[step.id] = "compute"
            err = _check_expr(step.expr, numeric)
            if err:
                errors.append(f"{step.id} 的表达式：{err}")
            else:
                numeric[step.id] = "number"
    # 程序必须以 present 或可展示的查询结尾（compute 结果没有话术就没法回答）
    if prog.steps and isinstance(prog.steps[-1], ComputeStep):
        errors.append("程序最后一步是 compute，缺少话术步骤（present）来组织回答")
    return errors


_BIN_OPS = {
    ast.Add: _op.add,
    ast.Sub: _op.sub,
    ast.Mult: _op.mul,
    ast.Div: _op.truediv,
}


def _check_expr(expr: str, known_numeric: dict[str, str]) -> str | None:
    """静态检查算术表达式：语法、白名单运算、引用必须是前序 count 步。"""
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError as exc:
        return f"表达式语法错误：{expr!r}（{exc.msg}）"

    def walk(n: ast.AST) -> str | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return None
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN_OPS:
            return walk(n.left) or walk(n.right)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return walk(n.operand)
        if isinstance(n, ast.Name):
            if n.id not in known_numeric:
                return f"引用了未定义或不参与算术的步骤 {n.id}"
            if known_numeric[n.id] == "group":
                return f"{n.id} 是分组结果（多行），不能直接参与算术；如需合计请先单独查 count"
            return None
        return f"表达式包含不允许的语法：{type(n).__name__}"

    return walk(node)


def eval_expr(expr: str, values: dict[str, float]) -> float:
    """求值算术表达式（校验过的表达式才允许进来）。除零抛 ZeroDivisionError。"""
    node = ast.parse(expr.strip(), mode="eval").body

    def walk(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN_OPS:
            return _BIN_OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -walk(n.operand)
        if isinstance(n, ast.Name):
            return float(values[n.id])
        raise ValueError(f"表达式包含不允许的语法：{type(n).__name__}")

    return walk(node)


# ---------------------------------------------------------------------------
# 执行器：逐步执行程序。query 步复用单计划管线（白名单校验已在生成侧做过，
# 这里再校验一次双保险），compute 步 AST 求值，present 步回填。
# ---------------------------------------------------------------------------

@dataclass
class ProgramResult:
    ok: bool = False
    answer: str = ""
    error: str = ""                      # 执行失败原因（供 ReAct 反馈）
    values: dict[str, Any] = field(default_factory=dict)   # 步骤 id → 结果
    program_text: str = ""               # 程序摘要（进对话历史）


# query 步声明了实体但生成的计划里找不到对应产物 = 索引映射失败（假人名/假地名）。
# 绝不能静默丢条件继续查——「李明辉管的桥」丢掉人名就成了全库统计（答非所问）。
_ENTITY_PROOF_LABELS = (
    ("manager", None),          # 产物在 plan.manager
    ("district", "地区="),
    ("township", "乡镇"),
    ("village", "村="),
    ("bridge_name", "桥梁名称"),
)


def _entity_lost(step_plan: dict[str, Any], plan: Any) -> str | None:
    """检查声明的实体是否被索引映射丢弃；返回丢失的实体键或 None。"""
    for key, label in _ENTITY_PROOF_LABELS:
        declared = step_plan.get(key)
        if not (isinstance(declared, str) and declared.strip()):
            continue
        if key == "manager":
            if not plan.manager:
                return key
        else:
            if not any(label in f.label for f in plan.filters):
                return key
    return None


def execute_program(
    prog: Program,
    conn: Any,
    cfg: Any,
    roles: Any,
    dialect: str,
    to_plan,
    validate_plan,
    index: dict[str, Any] | None = None,
) -> ProgramResult:
    """执行步骤程序。

    to_plan: llm._to_plan（计划 JSON → QueryPlan，含白名单归一）
    validate_plan: llm._validate_output
    index: 训练索引（实体白名单校验必须用，传空会让区县/桥名/人名筛选失效）
    """
    res = ProgramResult()
    res.program_text = prog.describe()
    values: dict[str, Any] = {}
    kinds: dict[str, str] = {}
    idx = index or {}

    for step in prog.steps:
        try:
            if isinstance(step, QueryStep):
                plan_errors = validate_plan(step.plan)
                if plan_errors:
                    res.error = f"{step.id} 查询计划校验失败：{'；'.join(plan_errors)}"
                    return res
                plan = to_plan(step.plan, cfg, roles, idx, allow_bare=True)
                if plan is None or plan.intent == "out_of_scope":
                    res.error = f"{step.id} 查询计划无法转换为合法查询"
                    return res
                lost = _entity_lost(step.plan, plan)
                if lost:
                    res.error = (
                        f"{step.id} 里的「{step.plan.get(lost)}」不在数据库索引中，"
                        "无法作为查询条件；请换用库中真实存在的实体或去掉该条件"
                    )
                    return res
                plan.raw = res.program_text
                from .engine import build_query, execute as _exec

                sql, params = build_query(plan, cfg, roles, dialect=dialect)
                columns, rows = _exec(conn, sql, params, dialect=dialect)
                if plan.intent == "count":
                    values[step.id] = int(rows[0][0]) if rows and rows[0][0] is not None else 0
                    kinds[step.id] = "count"
                elif plan.intent == "group":
                    values[step.id] = {str(r[0]): int(r[1] or 0) for r in rows}
                    kinds[step.id] = "group"
                else:  # 理论上多步程序到不了这里（校验层拦截）
                    res.error = f"{step.id} 的意图 {plan.intent} 不能出现在多步程序中"
                    return res
            elif isinstance(step, ComputeStep):
                err = _check_expr(step.expr, kinds)
                if err:
                    res.error = f"{step.id}：{err}"
                    return res
                val = eval_expr(step.expr, values)
                values[step.id] = round(val, 4)
                # fmt 记录到 kinds：present 回填时 percent 会乘 100 加百分号
                kinds[step.id] = step.fmt
            elif isinstance(step, PresentStep):
                res.answer = _fill_template(step.template, values, kinds)
        except ZeroDivisionError:
            res.error = "算术步骤除零（分母步骤查出 0），请检查分母查询条件"
            return res
        except Exception as exc:  # noqa: BLE001 - 执行失败必须可反馈给 ReAct
            res.error = f"{type(exc).__name__}: {str(exc)[:120]}"
            return res

    if not res.answer:
        # 没有 present 步：用默认组装（每个数值步骤一条）
        res.answer = _default_summary(prog, values, kinds)
    res.ok = True
    res.values = values
    return res


def _fmt_value(v: Any, kind: str, sid: str) -> str:
    if kind == "percent":
        return f"{float(v) * 100:.2f}%"
    if kind == "count":
        return str(int(v))
    if kind == "number":
        f = float(v)
        return str(int(f)) if f == int(f) else f"{f:.2f}"
    if kind == "group":
        pairs = list(v.items())
        head = "、".join(f"{k} {n} 座" for k, n in pairs[:8])
        more = f" 等 {len(pairs)} 组" if len(pairs) > 8 else ""
        return head + more
    return str(v)


def _fill_template(template: str, values: dict[str, Any], kinds: dict[str, str]) -> str:
    """把 {s1} 占位符回填为格式化后的步骤结果；未知占位符原样保留。"""
    import re as _re2

    def repl(m: _re2.Match) -> str:
        sid = m.group(1)
        if sid in values:
            return _fmt_value(values[sid], kinds.get(sid, "plain"), sid)
        return m.group(0)

    return _re2.sub(r"\{(s\d+)\}", repl, template)


def _default_summary(prog: Program, values: dict[str, Any], kinds: dict[str, str]) -> str:
    lines = []
    for step in prog.steps:
        if hasattr(step, "id") and step.id in values:
            lines.append(f"{step.id}：{_fmt_value(values[step.id], kinds.get(step.id, 'plain'), step.id)}")
    return "\n".join(lines) or "查询完成，但没有可展示的步骤结果。"
