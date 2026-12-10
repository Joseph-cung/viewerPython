"""本地大模型解析（意图识别 + 追问理解）。

设计原则（2026-12-08 架构升级：模型从"兜底"转正为"主通道"）：
- 规则层只处理"有把握"的问法（锁到实体/口径的精确匹配）；
  其余（裸查/取反/阈值/没听懂的追问）一律交给模型。
- 大模型只输出受限的结构化 JSON，不接触数据库、不生成 SQL。
- 所有输出经白名单校验（_validate_output + _to_plan）后才转成查询条件；
  非法输出带着错误反馈重试一次，仍非法则放弃——模型只选不造，防幻觉。
- 追问（「非混凝土的呢」「拱桥以外的」）由 plan_with_context 带着上一问
  条件重理解；模型不可用时 nlp._apply_context 做确定性取反兜底。
- 任何异常（模型未启动、超时、输出非法）都静默降级回规则结果。
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .db import IMPORTANT_CODE_KEY, Roles
from .nlp import CONTRAST_RE, OUT_OF_SCOPE_REPLY, Filter, QueryPlan
from .schema_card import card as _schema_card

SYSTEM_PROMPT = """你是 NCQL 桥梁核查数据的查询意图识别器。只输出 JSON，不要输出解释文字。
用户用中文提问，你把它翻译成下面的结构化字段。不确定或不属于本项目的字段一律留空或 null。

输出格式（所有键都必须出现）：
{
  "related": true/false,
  "intent": "count" | "list" | "group" | "detail" | "out_of_scope",
  "problem": "problem" | "normal" | null,
  "anomaly": true | false | null,
  "review": true | false | null,
  "abandoned": true | false | null,
  "hidden_degree": "标准值" | null,
  "material": "标准值" | null,
  "structure_type": "标准值" | null,
  "remedy_progress": "标准值" | null,
  "district": "区县名" | null,
  "township": "乡镇名" | null,
  "village": "村名" | null,
  "manager": "管护联络人姓名" | null,
  "bridge_name": "桥名" | null,
  "hidden_level": "数字" | null,
  "remedy_plan": "处置方案关键字" | null,
  "build_year": "四位年份" | null,
  "created_year": "四位年份" | null,
  "limit": 数字 | null,
  "recent": true | false,
  "group_dim": "township"|"district"|"hidden_level"|"remedy_plan"|"structure_type"|"material"|"build_decade"|"hidden_degree"|"review_state"|"anomaly_state"|"problem_state"|"manager" | null,
  "count_at_least": 数字 | null,
  "count_more_than": 数字 | null,
  "order_dir": "asc" | "desc" | null,
  "negated": ["要取反的字段名"],
  "build_year_op": "gt" | "lt" | null
}

取反（用户排除某个值时用）：
- 「非混凝土的桥梁」「不是砖石的」「拱桥以外/除了拱桥」= 对应字段照常填标准值，并加进 negated。
  例：material 填「钢筋混凝土」，negated 填 ["material"]。
- 可取反的字段只有：material、structure_type、hidden_degree、remedy_plan、
  remedy_progress、district、township、abandoned。没有排除语义时 negated 填 []。
- 「没有问题/无异常」这类口径否定不是取反，按口径规则填 problem/anomaly 即可。

建成年份比较：
- 「2000年以后/之后建的」= build_year=2000, build_year_op="gt"；「2000年以前/早于2000年」= "lt"。
- 「2000年建的」不带比较，build_year_op 填 null。

口径（务必严格区分，不要混用）：
- 异常/不正常/形变/沉降 = 有 InSAR 异常，anomaly=true。
- 正常/无异常/没异常 = 没有 InSAR 异常，anomaly=false。
- 有问题/隐患/病害/危险/风险/缺陷/损毁/不合格 = 隐患程度不是「无」（轻微/中等/严重缺损），problem="problem"。
- 没有问题/无问题/无隐患/完好/合格 = 隐患程度=「无」，problem="normal"。
- 能判断出具体隐患程度时优先填 hidden_degree（比 problem 更精确）；废弃/荒废/在用填 abandoned；材料、结构类型填对应标准值。
- 已核查/已审核 = review=true；未核查/待核查/没有核查 = review=false。
- 问数量/多少个/几座 = intent="count"；按乡镇/区县统计/分布 = intent="group"；某座桥的详情/坐标/建成年份 = intent="detail"。
- 按 XX 统计/XX 分布/各 XX 有多少 = intent="group"，group_dim 填对应维度：乡镇=township、区县/地区=district、隐患等级=hidden_level、处置方案=remedy_plan、结构类型=structure_type、结构材料=material、建成年代=build_decade、隐患程度=hidden_degree、核查状态=review_state、异常状态=anomaly_state、问题状态=problem_state、管护人/管理人员=manager。
- 「管理桥最多的前N个人/管护人」「谁管理的桥最多」= intent="group" + group_dim="manager" + limit=N（按管护人分组统计，组名取前 N）；「X和Y管理的桥分别是多少」= intent="group" + group_dim="manager" + manager 不可用，改用两个 count 步的程序（每人一个 query 步，plan 里 manager 分别填 X 和 Y）。
- 分组排序方向：「桥最少的N个区县/乡镇」「最少的在前」= order_dir="asc"；「最多的」不用填（默认 desc）。limit 填 N（「前3个」= limit=3）。
- 「拥有超过N个桥梁的乡镇/区县」「桥梁数量多于N的XX」= intent="group" + group_dim + count_more_than=N；「至少N个/不少于N个」= count_at_least=N。这类问法不需要其他筛选条件。

规则：
- **默认假设用户在问本项目数据**。数据库字段包括：桥名、桥梁编号、村、乡镇、县市区、地理位置、管护联络人、联系电话、经纬度、建设年份、隐患等级、处置方案、结构类型/材料等。用户提到具体桥名/人名/村名/乡镇/区县时，一律 related=true，把实体填进对应字段（村→village、镇/乡→township、县/市/区→district）。
- 例：「北斗村在哪个镇」= intent="group"，group_dim="township"，village="北斗村"（查该村的桥梁分布在哪些乡镇，直接回答归属）；「XX村属于哪个县」= intent="group"，group_dim="district"，village="XX村"。**用户问什么字段，就按什么字段分组/查询，答案必须是问的那个字段，不要答成桥梁清单。**
- 「肖中明管哪些桥」= 桥梁相关人员问题，related=true。
- 只有明确与桥梁核查数据无关的（天气、算术、写诗作文、纯闲聊、其他领域专业问题）才 related=false，intent="out_of_scope"。
- 区县名必须来自给定列表；桥名必须来自给定列表。
- remedy_plan 只能从「可选处置方案」里原样挑一个，挑不到就填 null，绝不要自己造词。
- 不要把"经纬度是多少"里的"多少"当成数量统计，问某座桥的属性时 intent="detail"。

【输出形态：复合统计必须输出步骤程序（steps）】
问题能一步查出来时，直接输出上面的单计划 JSON（不带 steps 键）。
问题需要「先查多个数、再做算术」时（占比/之差/之和/倍数/均值/分别统计），输出程序：

{
  "related": true,
  "steps": [
    {"id": "s1", "type": "query", "plan": {…单计划 JSON，intent 只能是 count 或 group…}},
    {"id": "s2", "type": "query", "plan": {…}},
    {"id": "s3", "type": "compute", "expr": "s1 / s2", "format": "percent" | "number"},
    {"id": "s4", "type": "present", "template": "需要重建的桥 {s1} 座，共 {s2} 座，占比 {s3}"}
  ]
}

程序规则：
- 每步 id 形如 s1、s2、…；plan **只填用到的键**（intent + 条件键），未用到的键全部省略，输出要短；
- compute 的 expr 只能引用**前序**步骤和四则运算（+ - * /），
  只有 count 步能参与算术（group 是多行结果，不能直接算）；
- format="percent" 时结果自动乘 100 带百分号；template 里用 {步骤id} 占位，
  **模板里绝不许写死任何数字**，数字由系统回填；
- 单步原则：能用一步查出来的绝不用两步（例如「异常的桥占比」如果没有捷径，才拆两步）；
- 最后一步必须是 present 或单步查询（compute 结尾无法组织回答）。
- 「张三和李四管的桥分别是多少」= 两个 query 步（manager 各自一个，intent=count）
  或一个 group 步按管护人分组；「A比B多几座」= 两个 count 步 + s3=s1-s2 + present。
"""


@dataclass
class LLMResult:
    plan: QueryPlan | None = None
    program: Any = None            # 步骤程序（qa_system.program.Program），复合统计用
    used: bool = False
    error: str = ""
    attempted: bool = False       # 确实请求过模型，而不只是做了规则判断
    elapsed: float = 0.0          # 实际模型请求耗时，不含 SQL


@dataclass
class ChatResult:
    """普通问答（与桥梁查询无关）的自由文本回答。"""
    answer: str = ""
    used: bool = False
    attempted: bool = False
    elapsed: float = 0.0
    error: str = ""


CHAT_SYSTEM_PROMPT = (
    "你是「NCQL 桥梁核查问答助手」，部署在桥梁核查数据查询系统里。\n"
    "桥梁数据统计由专门的查询通道处理；除此之外的普通问题"
    "（闲聊、常识、解释、计算、写作建议等）由你直接回答，用简体中文，简洁明了。\n"
    "要求：\n"
    "- 绝不编造桥梁核查数据。用户问桥梁数量/异常/隐患/某座桥信息等统计时，"
    "告诉对方直接提问（例如「异常的桥梁有多少个」「鸭婆桥的坐标」），系统会查数据库给出准确数字。\n"
    "- 本系统数据库中存有每座桥梁的管护联络人、联系电话、所在乡镇等业务数据，"
    "用户询问桥梁联系人/电话时，这不是隐私问题，应引导对方直接提问"
    "（例如「肖中明的手机号」「鸭婆桥的管理人员」），系统会查数据库回答。\n"
    "- 本系统只读，拒绝任何修改、删除、导出数据的操作请求。\n"
    "- 不确定的内容明确说不确定，不要胡编。"
)


def _headers(cfg: Config) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if cfg.llm_api_key:
        headers["Authorization"] = f"Bearer {cfg.llm_api_key}"
    return headers


def _service_available(cfg: Config) -> bool:
    """快速探测模型服务是否在线（2 秒超时，不做模型下载）。

    ollama 探 /api/tags，openai 兼容服务探 /v1/models。
    """
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        return False
    url = cfg.llm_models_url
    if not url:
        return False
    try:
        req = urllib.request.Request(url, headers=_headers(cfg), method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def probe(cfg: Config) -> bool:
    """供命令行诊断：模型服务当前是否可达。"""
    return _service_available(cfg)


def _decode_json(text: str) -> dict[str, Any] | None:
    """从模型输出里抠出 JSON 对象，容忍 ``` 包裹、前后废话。"""
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]
        text = text.strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            data = json.loads(text[start:end + 1])
            return data if isinstance(data, dict) else None
        except ValueError:
            return None
    return None


def _ask_ollama(cfg: Config, prompt: str, max_tokens: int | None = None) -> dict[str, Any] | None:
    """Ollama 原生 /api/generate。"""
    payload = {
        "model": cfg.llm_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": cfg.llm_temperature,
            "num_predict": max_tokens or cfg.llm_max_tokens,
        },
    }
    req = urllib.request.Request(
        cfg.llm_url.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return _decode_json(str(body.get("response", "")))


def _ask_openai(cfg: Config, prompt: str, max_tokens: int | None = None) -> dict[str, Any] | None:
    """OpenAI 兼容 /v1/chat/completions（vLLM / LM Studio / Xinference / 云端 API）。"""
    payload = {
        "model": cfg.llm_model,
        "messages": [
            {"role": "system", "content": "你只输出一个 JSON 对象，不要输出解释文字，不要用代码块包裹。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.llm_temperature,
        "max_tokens": max_tokens or cfg.llm_max_tokens,
        "stream": False,
    }
    # 透传服务商特有参数（如 Qwen3 的 chat_template_kwargs.enable_thinking）
    if cfg.llm_extra_params:
        payload.update(cfg.llm_extra_params)
    req = urllib.request.Request(
        cfg.llm_endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        return None
    message = choices[0].get("message") or {}
    return _decode_json(str(message.get("content", "")))


def _ask_model(cfg: Config, prompt: str, max_tokens: int | None = None) -> dict[str, Any] | None:
    """按 provider 调用模型，返回解析后的 JSON 对象。"""
    if cfg.llm_provider == "openai":
        return _ask_openai(cfg, prompt, max_tokens=max_tokens)
    if cfg.llm_provider == "ollama":
        return _ask_ollama(cfg, prompt, max_tokens=max_tokens)
    return None


def _ask_openai_text(cfg: Config, prompt: str, system: str) -> str:
    """OpenAI 兼容协议的自由文本回答（普通问答用，不要求 JSON）。"""
    payload = {
        "model": cfg.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.llm_temperature,
        "max_tokens": max(cfg.llm_max_tokens, 512),
        "stream": False,
    }
    if cfg.llm_extra_params:
        payload.update(cfg.llm_extra_params)
    req = urllib.request.Request(
        cfg.llm_endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("message") or {}).get("content", "")).strip()


def _ask_ollama_text(cfg: Config, prompt: str, system: str) -> str:
    """Ollama 原生协议的自由文本回答。"""
    payload = {
        "model": cfg.llm_model,
        "system": system,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": cfg.llm_temperature,
            "num_predict": max(cfg.llm_max_tokens, 512),
        },
    }
    req = urllib.request.Request(
        cfg.llm_url.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body.get("response", "")).strip()


def chat_reply(question: str, cfg: Config) -> ChatResult:
    """普通问答由大模型自由回答；任何失败都静默降级，由调用方回退到拒答话术。"""
    result = ChatResult()
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        result.error = "未启用"
        return result
    if not _service_available(cfg):
        result.error = "模型服务不可用"
        return result
    try:
        started = time.perf_counter()
        result.attempted = True
        if cfg.llm_provider == "openai":
            text = _ask_openai_text(cfg, question, CHAT_SYSTEM_PROMPT)
        elif cfg.llm_provider == "ollama":
            text = _ask_ollama_text(cfg, question, CHAT_SYSTEM_PROMPT)
        else:
            result.error = "未知 provider"
            return result
        result.elapsed = time.perf_counter() - started
        if text:
            result.answer = text
            result.used = True
        else:
            result.error = "模型无输出"
    except Exception as exc:  # noqa: BLE001 - 闲聊失败绝不能让问答崩掉
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result


def has_named_bridge(plan: QueryPlan) -> bool:
    """计划里是否锁定了具体桥名/编号（用于保护规则的精确匹配不被模型覆盖）。"""
    return any("桥梁名称" in f.label or "桥梁编号" in f.label for f in plan.filters)


def has_manager_filter(plan: QueryPlan) -> bool:
    """计划里是否锁定了具体管理人员（同样不允许模型改写）。"""
    return bool(plan.manager)


# 问句里带「超过/至少/不少于 + 数字」= 组内数量阈值问法，规则层无法表达
_THRESHOLD_HINT_RE = re.compile(r"(?:超过|多于|不少于|至少|不足|低于|大于|多于|少于|不到|不满)\s*[\d一二三四五六七八九十百千万两]")


def needs_fallback(plan: QueryPlan) -> bool:
    """判断规则结果是否"相关但没听懂"，才需要大模型兜底。

    触发场景：
    1. 规则走了错别字模糊匹配，可能误伤（如「帮我统计一下桥」-> 「寺下桥」）；
    2. 规则只给出了「没有任何条件的列表/计数」——说明它没提取到任何口径/实体，
       这时交给模型再理解一次（如「哪些桥需要马上修」「桥梁数量超过20个的区县」）；
    3. 问句带数量阈值（超过/至少/不少于 N 个）——规则层不支持 HAVING，
       必须交给模型翻译成组内计数条件（如「拥有超过10个桥梁的乡镇」）。

    明确无关（out_of_scope）、已正确解释的概念问题（explain）、
    以及规则已经锁定口径的普通查询都不兜底，保证既有口径不被模型改写。
    """
    # 取反/排除类问法（「非混凝土的桥」「拱桥以外」）：规则层不做取反语义，
    # 一律交给模型基于条件重理解（模型离线时由 nlp._apply_context 确定性取反兜底）
    if CONTRAST_RE.search(plan.raw or ""):
        return True

    if any("最接近" in n for n in plan.notes):
        return True

    if plan.intent == "group" and plan.having_gte is None and plan.having_gt is None:
        if _THRESHOLD_HINT_RE.search(plan.raw or ""):
            return True

    # 裸列表：什么都没筛出来，说明没听懂
    if (
        plan.intent == "list"
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and not plan.manager
    ):
        return True

    # 裸计数：没有任何条件却直接 COUNT 全表（如「桥梁数量超过20个的区县」
    # 被误判成「有多少座桥」），交给模型重新理解；模型也理解成总数时保留规则结果
    if (
        plan.intent == "count"
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and not plan.manager
    ):
        return True
    return False


def _pick(value: Any, candidates: list[str]) -> str | None:
    """只允许返回训练索引里出现过的实体，防止模型幻觉出字段值。"""
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    for c in candidates:
        if c == v or v in c or c in v:
            return c
    return None


def _to_plan(
    data: dict[str, Any],
    cfg: Config,
    roles: Roles,
    index: dict[str, Any],
    allow_bare: bool = False,
) -> QueryPlan | None:
    """把模型 JSON 转成 QueryPlan；所有字段都经白名单校验。"""
    if data.get("related") is False or data.get("intent") == "out_of_scope":
        plan = QueryPlan(raw="")
        plan.intent = "out_of_scope"
        return plan

    intent = data.get("intent")
    if intent not in {"count", "list", "group", "detail"}:
        return None

    plan = QueryPlan(raw="")
    plan.intent = intent

    # JSON 列表达式：后面所有 fields 内的字段筛选都依赖它，必须在使用前定义
    # （曾因插入新字段块被挤到使用之后，NameError 导致模型兜底静默失败）
    json_col = roles.json_column
    json_ok = bool(json_col and json_col.replace("_", "").isalnum())

    # 口径：问题和异常互斥（与规则层保持一致）
    anomaly = data.get("anomaly")
    if anomaly is True and roles.anomaly_expr:
        plan.anomaly = True
    elif anomaly is False and roles.anomaly_expr:
        plan.anomaly = False

    problem = data.get("problem")
    if problem in {"problem", "normal"} and plan.anomaly is None:
        if roles.problem_expr or roles.problem_column:
            plan.problem = problem

    review = data.get("review")
    # 核查状态在 fields->>'review'（无独立列），有 json_column 即可接受。
    _review_ok = bool(roles.review_column or roles.json_column)
    if review is True and _review_ok:
        plan.review = True
    elif review is False and _review_ok:
        plan.review = False

    idx = index or {}
    negated_raw = data.get("negated")
    # 取反字段：只接受白名单内的键名，其他一律忽略（防幻觉）
    negated = (
        {n for n in negated_raw if isinstance(n, str)}
        if isinstance(negated_raw, list)
        else set()
    ) & {"material", "structure_type", "hidden_degree", "remedy_plan",
         "remedy_progress", "district", "township", "abandoned"}
    district = _pick(data.get("district"), idx.get("cities", []))
    township = _pick(data.get("township"), idx.get("regions", []))
    bridge = _pick(data.get("bridge_name"), idx.get("names", []))

    if bridge and roles.name_expr != "NULL":
        plan.filters.append(Filter(f"{roles.name_expr} LIKE %s", (f"%{bridge}%",), f"桥梁名称含“{bridge}”"))
        plan.intent = "detail"
    if district:
        # 地区口径必须与规则层完全一致：优先用语义层的区县维度（按编号段归属，
        # 能纠正地址被错填的记录）。模型路径原先只按地址前缀 LIKE，
        # 与规则层差出 1 座（醴陵市 308 vs 307），同一问题两个答案不能接受。
        from . import semantics as _semantics

        dim = _semantics.dimension("district") if _semantics.available(roles) else None
        if dim is not None:
            sql, params, label = f"({dim.sql}) = %s", (district,), f"地区={district}"
        else:
            prefix = next((p for p, d in idx.get("city_prefixes", {}).items() if d == district), None)
            if prefix and roles.code_column and roles.region_column:
                sql = f"({roles.region_column} LIKE %s OR {roles.code_column} LIKE %s)"
                params = (f"{district}%", f"%-{prefix}%")
                label = f"地区={district}（含编号前缀{prefix}）"
            elif roles.region_column:
                sql = f"{roles.region_column} LIKE %s"
                params = (f"{district}%",)
                label = f"地区={district}"
            else:
                sql, params, label = "", (), ""
        if sql:
            if "district" in negated:
                sql, label = f"NOT ({sql})", label.replace("=", "≠", 1)
            plan.filters.append(Filter(sql, params, label))
    if township and roles.region_column:
        sql = f"{roles.region_column} LIKE %s"
        params = (f"%{township}%",)
        label = f"乡镇含“{township}”"
        if "township" in negated:
            sql, label = f"NOT ({sql})", f"乡镇不含“{township}”"
        plan.filters.append(Filter(sql, params, label))

    # 村：存放在 important_target 的「村」字段，按桥梁编号子查询关联
    # （quick_reporting 本身没有村字段）。模型输出的村名无法白名单校验
    # （索引里没有村列表），只做基本格式校验；查不到时结果为空再明确告知。
    village = data.get("village")
    if (
        isinstance(village, str)
        and re.fullmatch(r"[\u4e00-\u9fff]{2,8}村?", village.strip())
        and cfg.important_table
        and roles.json_column
        and roles.json_column.replace("_", "").isalnum()
    ):
        v = village.strip()
        code_key = cfg.json_code_key or "bridgeCode"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", code_key):
            code_key = "bridgeCode"
        code_expr = f"(q.{roles.json_column} ->> '{code_key}')"
        plan.filters.append(
            Filter(
                f"({code_expr} IN (SELECT i.fields ->> '{IMPORTANT_CODE_KEY}' "
                f"FROM {cfg.important_table} i WHERE i.{cfg.project_column} = %s "
                f"AND i.fields ->> '村' LIKE %s))",
                (cfg.project_code, f"%{v}%"),
                f"村={v}",
            )
        )

    level = data.get("hidden_level")
    if level is not None and json_ok and str(level).isdigit():
        plan.filters.append(Filter(f"({json_col} ->> 'hiddenLevel') = %s", (str(level),), f"隐患等级={level}"))
        plan.problem = None

    # 管护人过滤（程序协议的 query 步用，如「张三和李四管的桥分别是多少」）。
    # 人名必须命中训练索引（精确匹配），假人名（动词被当成名字）直接丢弃——
    # 「需要维护的桥」被抓成 管理人员=需要 的教训：查无此人宁可 None 交给上层。
    mgr = data.get("manager")
    if isinstance(mgr, str) and mgr.strip():
        mgr = mgr.strip()
        known = idx.get("managers", [])
        if mgr in known:
            plan.manager = mgr
        else:
            near = [m for m in known if isinstance(m, str) and len(m) == len(mgr)
                    and sum(a != b for a, b in zip(m, mgr)) == 1]
            if len(near) == 1:
                plan.manager = near[0]

    remedy = data.get("remedy_plan")
    allowed_remedy = idx.get("remedy_plans") or []
    if remedy and json_ok and isinstance(remedy, str) and len(remedy) <= 12:
        # 只接受库里真实存在的方案值，否则模型会把「马上修」这类口语当成字段值
        if not allowed_remedy or remedy in allowed_remedy:
            if "remedy_plan" in negated:
                plan.filters.append(
                    Filter(
                        f"NOT (({json_col} ->> 'remedyPlan') LIKE %s)",
                        (f"%{remedy}%",),
                        f"处置方案不含“{remedy}”",
                    )
                )
            else:
                plan.filters.append(
                    Filter(f"({json_col} ->> 'remedyPlan') LIKE %s", (f"%{remedy}%",), f"处置方案含“{remedy}”")
                )
            # 方案比「有问题」更精确，两者叠加会把结果筛空（如「哪些桥需要马上修」）
            plan.problem = None
    # ---- 字典化字段：值必须经 vocab 归一到标准值，映射不上的一律丢弃 ----
    # 整治进度：vocab 白名单归一（「还没修」→未启动）
    rp = data.get("remedy_progress")
    if rp:
        from .vocab import normalize as _norm_rp
        std_rp = _norm_rp(rp, "remedy_progress")
        if std_rp:
            plan.remedy_progress = std_rp
            plan.remedy_progress_negated = "remedy_progress" in negated

    abandoned = data.get("abandoned")
    if abandoned is not None:
        from .vocab import normalize as _norm
        normed = _norm(abandoned, "abandoned")
        if normed == "true":
            plan.abandoned = True
        elif normed == "false":
            plan.abandoned = False
        # 取反语义：模型填了「在用」却要求取反 = 问废弃（反之亦然）
        if plan.abandoned is not None and "abandoned" in negated:
            plan.abandoned = not plan.abandoned

    from .vocab import normalize as _norm_value
    for key, json_key, label in (
        ("hidden_degree", roles.degree_key, "隐患程度"),  # 真实库(test/prod)为「隐患程度」
        ("material", "material", "结构材料"),
        ("structure_type", "structureType", "结构类型"),
    ):
        value = data.get(key)
        if not (value and json_ok):
            continue
        std = _norm_value(value, key)
        if std:
            expr = f"({json_col} ->> '{json_key}')"
            if key in negated:
                # 取反走 IS DISTINCT FROM：值本身为 NULL 的桥也算「不是」（补集语义）
                plan.filters.append(Filter(f"{expr} IS DISTINCT FROM %s", (std,), f"{label}≠{std}"))
            else:
                plan.filters.append(Filter(f"{expr} = %s", (std,), f"{label}={std}"))
            if key == "hidden_degree":
                # 具体程度比「有问题」口径更精确，两者叠加会把结果筛空
                plan.problem = None

    build_year = data.get("build_year")
    if build_year and json_ok and re_fullmatch_year(build_year):
        by_op = data.get("build_year_op")
        if by_op in {"gt", "lt"}:
            # 年份比较：fields 里是「2000」这类文本，先守卫 4 位数字再 CAST 比较
            year = int(build_year)
            op_sql = ">" if by_op == "gt" else "<"
            word = "晚于" if by_op == "gt" else "早于"
            plan.filters.append(
                Filter(
                    f"(({json_col} ->> 'buildYear') ~ '^\\d{{4}}' AND "
                    f"CAST(SUBSTRING({json_col} ->> 'buildYear' FROM 1 FOR 4) AS INTEGER) {op_sql} %s)",
                    (year,),
                    f"建成年份{word}{year}",
                )
            )
        else:
            plan.filters.append(Filter(f"({json_col} ->> 'buildYear') LIKE %s", (f"%{build_year}%",), f"建成年代={build_year}"))
    created_year = data.get("created_year")
    if created_year and roles.time_column and re_fullmatch_year(created_year) and not build_year:
        plan.filters.append(Filter(f"CAST({roles.time_column} AS TEXT) LIKE %s", (f"{created_year}%",), f"创建年份={created_year}"))

    limit = data.get("limit")
    if isinstance(limit, int) and 1 <= limit <= 500:
        plan.limit = limit
    elif intent == "list":
        plan.limit = 50
    elif intent == "group":
        plan.limit = 500

    # 组内数量阈值：「拥有超过N个桥梁的乡镇」「至少N个XX」→ HAVING COUNT(*)
    # 只接受合理范围的整数，其他一律丢弃（防模型幻觉出负数/超大值）
    cat = data.get("count_at_least")
    cmt = data.get("count_more_than")
    if isinstance(cat, int) and 1 <= cat <= 10000:
        plan.having_gte = cat
    if isinstance(cmt, int) and 0 <= cmt <= 10000:
        plan.having_gt = cmt

    if data.get("recent") is True and roles.time_column:
        if not limit:
            plan.limit = 10
        plan.order_by = "time_desc"

    if intent == "group":
        # 分组维度：模型给了 group_dim 就按语义层白名单校验（用维度中文名做回答文案）；
        # 没给才回退到地区列（旧行为，兼容老问法）
        from .semantics import dimension as _dim

        group_dim = data.get("group_dim")
        explicit_dim = isinstance(group_dim, str) and _dim(group_dim) is not None
        if explicit_dim:
            dim_obj = _dim(group_dim)
            plan.group_by = dim_obj.id
            plan.group_label = dim_obj.label
        else:
            plan.group_by = roles.region_column or roles.city_column
        if not plan.group_by:
            plan.intent = "count"
        # 排序方向：「最少的N个/最少的」= asc（默认 desc=最多的在前）
        if data.get("order_dir") == "asc":
            plan.order_dir = "asc"

    if (
        not allow_bare
        and intent != "group"
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and plan.abandoned is None
        and plan.remedy_progress is None
    ):
        return None
    if intent == "group":
        # group 至少要有一项实质内容，防止模型只输出 intent=group 时退化为全表分布：
        # ① 模型明确给出合法分组维度（如「各乡镇有多少座桥」）② 任何筛选/口径 ③ 组内数量阈值
        has_condition = bool(plan.filters) or plan.problem is not None or plan.anomaly is not None or plan.review is not None
        has_threshold = plan.having_gte is not None or plan.having_gt is not None
        if not (explicit_dim or has_condition or has_threshold):
            return None
    return plan


def re_fullmatch_year(value: Any) -> bool:
    s = str(value)
    return len(s) == 4 and s.isdigit() and 1900 <= int(s) <= 2100


# ---------------------------------------------------------------------------
# 校验层：确定性代码不信任模型输出。首次输出非法时，把错误反馈给模型重试一次；
# 仍非法则放弃本次解析（上层回退规则/诚实拒答），绝不带着非法计划查库。
# ---------------------------------------------------------------------------

_NEGATABLE_KEYS = ("material", "structure_type", "hidden_degree",
                   "remedy_plan", "remedy_progress", "district", "township", "abandoned")


def _validate_output(data: Any) -> list[str]:
    """校验模型输出，返回错误列表（空 = 合法）。

    兼容两种形态：单计划 JSON（旧协议，绝大多数问题）与步骤程序（steps，
    复合统计）。程序形态递归复用本函数校验每个 query 步的 plan。
    """
    if not isinstance(data, dict):
        return ["输出必须是 JSON 对象"]
    if data.get("related") is False:
        return []
    if isinstance(data.get("steps"), list):
        from .program import parse_program, validate_program

        prog = parse_program(data)
        if prog is None:
            return [
                "steps 结构非法：每步必须是 {id: s1…, type: query|compute|present, …}，"
                "query 步要带 plan 对象，步数不超过 6"
            ]
        return validate_program(prog, _validate_output)
    errors: list[str] = []
    if data.get("intent") not in {"count", "list", "group", "detail"}:
        errors.append("intent 必须是 count/list/group/detail 之一")
    negated_raw = data.get("negated")
    if negated_raw not in (None, []) and not isinstance(negated_raw, list):
        errors.append("negated 必须是字符串数组")
    if isinstance(negated_raw, list):
        bad = [n for n in negated_raw if n not in _NEGATABLE_KEYS]
        if bad:
            errors.append(f"negated 里的 {bad} 不是可取反字段，只能选：{list(_NEGATABLE_KEYS)}")
    from .vocab import all_fields, normalize as _norm
    vocab = all_fields()
    for key in ("hidden_degree", "material", "structure_type", "remedy_plan", "remedy_progress"):
        v = data.get(key)
        if v and not _norm(v, key):
            field = vocab.get(key)
            allowed = "、".join(field.values.keys()) if field else "字典值域"
            errors.append(f"{key} 的值「{v}」不在值域内，只能选：{allowed}")
    return errors


def _ask_plan(prompt: str, cfg: Config, max_tokens: int | None = None) -> tuple[dict[str, Any] | None, float]:
    """调模型生成计划/程序 JSON；首次输出非法时带着错误反馈重试一次。

    max_tokens：程序输出（多步 plan+模板）比单计划长得多，调用方应给更大的
    token 预算——配置默认 300 连一个全键单计划都会被截断（finish=length）。
    """
    started = time.perf_counter()
    data = _ask_model(cfg, prompt, max_tokens=max_tokens)
    if data is not None:
        errors = _validate_output(data)
        if errors:
            retry_prompt = (
                prompt
                + "\n\n你上一次的输出存在以下问题：\n- "
                + "\n- ".join(errors)
                + "\n请严格按规则重新输出完整 JSON。"
            )
            retried = _ask_model(cfg, retry_prompt, max_tokens=max_tokens)
            if retried is not None:
                data = retried
    return data, time.perf_counter() - started


def _context_block(idx: dict[str, Any]) -> str:
    """注入 prompt 的素材：库画像卡 + 训练索引实体 + 字段字典。"""
    from .vocab import prompt_text as _vocab_text

    card = _schema_card()
    head = f"【数据库真实值域分布（值:数量）】\n{card}\n\n" if card else ""
    return (
        head
        + f"可选区县：{', '.join(idx.get('cities', [])[:30])}\n"
        + f"可选乡镇示例：{', '.join(idx.get('regions', [])[:40])}\n"
        + f"可选桥名示例：{', '.join(idx.get('names', [])[:80])}\n"
        + f"可选处置方案：{', '.join(idx.get('remedy_plans', [])[:20]) or '（无）'}\n"
        + "\n字段字典（口语词必须映射到下面的标准字段与标准值）：\n"
        + f"{_vocab_text()}\n"
    )


def fallback_unknown(
    question: str,
    cfg: Config,
    roles: Roles,
    index: dict[str, Any],
) -> LLMResult:
    """规则判定为范围外时，让模型判断是否为项目新问法；明确无关则维持拦截。"""
    result = LLMResult()
    if not _service_available(cfg):
        return result
    idx = index or {}
    context = _context_block(idx)
    prompt = SYSTEM_PROMPT + "\n" + context + "\n用户问题：" + question + "\n只输出 JSON："
    try:
        started = time.perf_counter()
        result.attempted = True
        data, result.elapsed = _ask_plan(prompt, cfg, max_tokens=max(cfg.llm_max_tokens, 900))
        if not data:
            return result
        plan = _to_plan(data, cfg, roles, idx)
        if plan is None or plan.intent == "out_of_scope":
            return result
        plan.raw = question
        plan.notes.append("由本地模型辅助理解")
        result.plan, result.used = plan, True
    except Exception as exc:  # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result


def _prev_condition_text(context: dict[str, Any]) -> str:
    """把上一问的快照渲染成给模型看的条件文本；无可继承条件返回空串。"""
    ctx = context or {}
    labels: list[str] = []
    if ctx.get("problem") == "problem":
        labels.append("有问题（隐患程度≠无）")
    elif ctx.get("problem") == "normal":
        labels.append("无问题（隐患程度=无）")
    if ctx.get("anomaly") is True:
        labels.append("有 InSAR 异常")
    elif ctx.get("anomaly") is False:
        labels.append("无 InSAR 异常")
    if ctx.get("review") is True:
        labels.append("已核查")
    elif ctx.get("review") is False:
        labels.append("未核查")
    if ctx.get("abandoned") is True:
        labels.append("已废弃")
    elif ctx.get("abandoned") is False:
        labels.append("在用")
    if ctx.get("remedy_progress"):
        mark = "≠" if ctx.get("remedy_progress_negated") else "="
        labels.append(f"整治进度{mark}{ctx['remedy_progress']}")
    labels.extend(f.label for f in (ctx.get("filters") or []))
    return "；".join(labels)


def plan_with_context(
    question: str,
    context: dict[str, Any],
    cfg: Config,
    roles: Roles,
    index: dict[str, Any],
) -> LLMResult:
    """追问模式：把上一问条件一起交给模型，让它输出修正后的完整计划。

    解决规则层永远做不完的追问语义（「非混凝土的呢」「拱桥以外的桥」
    「换成中等缺损的呢」）：模型决定沿用/取反/替换，输出与主通道同一套
    JSON 计划，经同一校验层白名单校验。模型不可用或上一问无可继承条件时
    返回 used=False，由调用方走规则承接。
    """
    result = LLMResult()
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        return result
    prev_text = _prev_condition_text(context)
    if not prev_text:
        return result
    if not _service_available(cfg):
        result.error = "模型服务不可用"
        return result
    idx = index or {}
    prompt = (
        SYSTEM_PROMPT
        + "\n" + _context_block(idx)
        + "\n【追问模式】本句是对上一问的追问或修正。\n"
        + f"上一问的条件：{prev_text}\n"
        + "规则：\n"
        + "- 默认沿用上一问的全部条件，输出的 JSON 必须包含沿用后的完整条件；\n"
        + "- 本句出现「非X / 不是X / X以外 / 除了X」时，把对应字段照常填标准值并加进 negated；\n"
        + "- 本句明确给出新值或新实体时，用新值替换旧值；\n"
        + "- 本句与上一问完全无关时，忽略上一问按独立问题解析。\n"
        + "\n用户问题：" + question + "\n只输出 JSON："
    )
    try:
        result.attempted = True
        data, result.elapsed = _ask_plan(prompt, cfg, max_tokens=max(cfg.llm_max_tokens, 900))
        if not data:
            result.error = "模型无输出或输出未通过校验"
            return result
        plan = _to_plan(data, cfg, roles, idx)
        if plan is None or plan.intent == "out_of_scope":
            result.error = "模型输出未通过校验"
            return result
        plan.raw = question
        plan.notes.append("由本地模型辅助理解")
        result.plan, result.used = plan, True
    except Exception as exc:  # noqa: BLE001 - 追问失败必须回退规则承接
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result


def fallback(
    question: str,
    rule_plan: QueryPlan,
    cfg: Config,
    roles: Roles,
    index: dict[str, Any],
    force: bool = False,
) -> LLMResult:
    """规则结果不确定时调用本地模型；失败一律返回原规则结果。

    force=True 时跳过 needs_fallback 判断：用于「规则以为听懂了、但查出来是空」
    这种只有执行后才知道的情况。
    """
    result = LLMResult()
    if not cfg.llm_enabled:
        return result
    if not force and not needs_fallback(rule_plan):
        return result
    if not _service_available(cfg):
        result.error = "模型服务不可用"
        return result

    idx = index or {}
    prompt = SYSTEM_PROMPT + "\n" + _context_block(idx) + "\n用户问题：" + question + "\n只输出 JSON："

    try:
        result.attempted = True
        data, result.elapsed = _ask_plan(prompt, cfg, max_tokens=max(cfg.llm_max_tokens, 900))
        if not data:
            result.error = "模型无输出或输出未通过校验"
            return result
        # 兼容两种形态：规则没听懂的复合统计（占比/之差）模型可能输出 steps 程序
        return _absorb_answer(result, data, question, cfg, roles, idx)
    except Exception as exc:  # noqa: BLE001 - 兜底必须吞掉所有异常
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result


# ---------------------------------------------------------------------------
# Agent 主通道（2026-12-09）：意图理解 = 当前问题 + 完整对话历史 + schema 值域。
#
# 旧架构的缺陷：记忆只有「上一问快照」，且只在取反/没听懂时送模型。于是
# 「2000年以后建的桥」→「其中混凝土的是哪些」这类**追加条件**的追问，
# 规则层把本句当独立问题，历史条件整个丢失（答成全库 1076 座）。
#
# 本通道不做「上一问条件的机械拼接」——那是规则层永远穷举不完的。
# 它把整段对话历史交给模型，由模型判断本轮是 追加/替换/取反/收窄/独立新问题，
# 直接输出**合并后的完整计划**，再走与主通道同一套白名单校验。
# ---------------------------------------------------------------------------

AGENT_RULES = """【Agent 意图理解规则】
你现在看到的不是孤立的一句话，而是一段对话。数据库查询计划必须反映用户的真实意图。

1. 判断本轮与历史的关系，四选一：
   - 追加（最常见）：本轮在历史结果上再加条件。「其中混凝土的」「这里面有问题的」
     「那其中隐患程度严重的呢」→ 输出 = 历史条件 + 本轮新条件。
   - 替换：明确换掉某个维度。「换成石拱桥」「改成醴陵市的」→ 该维度用新值，其余历史条件保留。
   - 取反：排除某个值。「非混凝土的」「拱桥以外的」→ 字段填标准值并加进 negated。
   - 独立新问题：与历史无关（换了话题、问的是别的东西）→ 忽略历史，只按本轮解析。

2. 「其中 / 这里面 / 这些 / 它们 / 上面 / 刚才那批 / 上述」= 指向历史结果集，
   必须把历史的筛选条件一起带上，**绝不能只按本轮字面查全库**。

3. 输出必须是**合并后的完整条件**，不是增量。历史里已有的条件要显式重新填进 JSON
   （例如历史是 build_year=2000 + build_year_op=gt，本轮追加混凝土，
   就要同时输出 build_year、build_year_op 和 material）。

4. intent 跟随本轮问法：本轮问「有哪些/哪些」= list，问「多少座」= count，
   问「按XX分布」= group；本轮只是追加条件没改问法时，沿用历史的 intent。

5. 拿不准本轮是否依赖历史时，倾向于**带上历史条件**（宁可窄一点，不要答成全库）。
"""


def _absorb_answer(
    result: LLMResult,
    data: dict[str, Any],
    question: str,
    cfg: Config,
    roles: Roles,
    idx: dict[str, Any],
) -> LLMResult:
    """把模型输出（单计划 JSON 或 steps 程序）吸收进 LLMResult，供 agent/replan 共用。"""
    if isinstance(data.get("steps"), list):
        from .program import parse_program, validate_program

        prog = parse_program(data)
        if prog is None:
            result.error = "程序结构非法"
            return result
        errs = validate_program(prog, _validate_output)
        if errs:
            result.error = "程序校验失败：" + "；".join(errs)
            return result
        result.program = prog
        result.used = True
        if prog.single_query:
            # 单步程序退化为单计划通道：走现有回答格式化与历史记录
            result.plan = _to_plan(prog.steps[0].plan, cfg, roles, idx)
            if result.plan is not None:
                result.plan.raw = question
                result.plan.notes.append("由本地模型辅助理解")
        return result
    plan = _to_plan(data, cfg, roles, idx)
    if plan is None:
        result.error = "模型输出未通过校验"
        return result
    plan.raw = question
    plan.notes.append("由本地模型辅助理解")
    result.plan, result.used = plan, True
    return result


def agent_plan(
    question: str,
    history: Any,
    cfg: Config,
    roles: Roles,
    index: dict[str, Any],
) -> LLMResult:
    """Agent 主通道：吃「当前问题 + 对话历史 + schema 值域」输出查询计划或步骤程序。

    复合统计（占比/之差/之和/分别统计）时模型输出 steps 程序（result.program）；
    单步查询输出旧单计划（result.plan）。程序非法时经 _ask_plan 已带错误重试一次，
    仍非法则 used=False 由调用方回退规则层结果。
    """
    result = LLMResult()
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        return result
    if not _service_available(cfg):
        result.error = "模型服务不可用"
        return result

    idx = index or {}
    history_text = ""
    try:
        history_text = history.render() if history is not None else ""
    except Exception:  # noqa: BLE001 - 记忆层异常不能阻断问答
        history_text = ""

    prompt = (
        SYSTEM_PROMPT
        + "\n" + _context_block(idx)
        + "\n" + AGENT_RULES
        + ("\n" + history_text if history_text else "\n【对话历史】无，本轮是会话第一问。\n")
        + "\n用户本轮问题：" + question + "\n只输出 JSON："
    )
    try:
        result.attempted = True
        data, result.elapsed = _ask_plan(prompt, cfg, max_tokens=max(cfg.llm_max_tokens, 900))
        if not data:
            result.error = "模型无输出或输出未通过校验"
            return result
        return _absorb_answer(result, data, question, cfg, roles, idx)
    except Exception as exc:  # noqa: BLE001 - 主通道异常必须可回退
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result


# ---------------------------------------------------------------------------
# 质检层（ReAct-lite）：执行结果可疑时，带着执行反馈让模型重新规划一次。
# 只在「0 行」和「口径与问题明显不符」两种情况下触发，不做全套多轮 ReAct
# ——每问都跑两三轮模型会让延迟翻倍，收益不成比例。
# ---------------------------------------------------------------------------

QC_RULES = """【质检重规划】
你上一次给出的查询计划/程序执行后出了问题（见执行反馈）。请判断原因并修正。

修正原则：
- 条件叠加过严（例如同时限定了年份和材料，但用户本意只要其中一个）→
  放宽最可能多余的那个条件；
- 字段选错 → 换成值域里更合适的字段或标准值；
- 程序步骤错误（引用了 group 步做算术、缺少话术步骤、除零）→ 修正步骤结构；
- 如果本意就是这些条件、库里确实没有，不要为了凑出数据而删条件：
  保持原样，调用方会如实告知「按该条件没有查到」。

仍然按原输出协议输出完整 JSON（单计划或 steps 程序）。
"""


def _replan_prompt_base(question: str, history: Any, idx: dict[str, Any]) -> str:
    """重规划 prompt 的公共部分：系统协议 + 素材 + 历史 + 本轮问题。"""
    history_text = ""
    try:
        history_text = history.render() if history is not None else ""
    except Exception:  # noqa: BLE001
        history_text = ""
    return (
        SYSTEM_PROMPT
        + "\n" + _context_block(idx)
        + "\n" + AGENT_RULES
        + ("\n" + history_text if history_text else "")
        + f"\n用户本轮问题：{question}\n"
    )


def replan(
    question: str,
    history: Any,
    previous_plan_text: str,
    feedback: str,
    cfg: Config,
    roles: Roles,
    index: dict[str, Any],
) -> LLMResult:
    """质检重规划：带着上一轮计划与执行反馈，让模型修正后重新输出。

    输出协议与主通道一致（单计划或 steps 程序都能解析）。
    """
    result = LLMResult()
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        return result
    if not _service_available(cfg):
        result.error = "模型服务不可用"
        return result

    idx = index or {}
    prompt = (
        _replan_prompt_base(question, history, idx)
        + f"你上一次输出的查询条件：{previous_plan_text or '（无）'}\n"
        + f"执行反馈：{feedback}\n"
        + "\n" + QC_RULES
        + "\n只输出 JSON："
    )
    try:
        result.attempted = True
        data, result.elapsed = _ask_plan(prompt, cfg, max_tokens=max(cfg.llm_max_tokens, 900))
        if not data:
            result.error = "模型无输出或输出未通过校验"
            return result
        result = _absorb_answer(result, data, question, cfg, roles, idx)
        if result.used and result.plan is not None:
            result.plan.notes.append("质检后重新规划")
    except Exception as exc:  # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result


# ---------------------------------------------------------------------------
# ReAct 自检（reflect）：多步程序执行成功后，把「问题 + 程序 + 每步结果」送回
# 模型验证一次「结果是否真的回答了问题」。只对多步程序触发（单步结果由
# format_answer 的口径标题保证对齐），控制延迟。
# ---------------------------------------------------------------------------

REFLECT_PROMPT = """你是查询结果的质检员。判断「执行结果」是否真正回答了「用户问题」。

检查点：
1. 结果的口径和问题问的是同一件事吗（问占比答了占比、问之差答了差值）？
2. 程序步骤的组合逻辑对吗（分子分母选对了、相减的方向对了、查的条件是问题问的）？
3. 数值合理性：问题问「多几座/多多少」而答案出现负数，说明方向反了——话术应改为
   如实陈述（例如「A 比 B 少 N 座」）或调换相减方向；占比应为 0~100% 之间的百分数。
4. 有没有明显的答非所问（问两个管护人各自多少，只答了一个；问 A 却答成全库总数）？

只输出 JSON：{"verdict": "ok" 或 "wrong", "feedback": "wrong 时用一句话说清哪里不对，ok 时为空"}
"""


def reflect_program(
    question: str,
    program_text: str,
    result_summary: str,
    cfg: Config,
) -> tuple[bool, str]:
    """多步程序自检。返回 (是否通过, 不通过时的反馈)。模型不可用时视为通过（不阻塞）。"""
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        return True, ""
    if not _service_available(cfg):
        return True, ""
    prompt = (
        f"用户问题：{question}\n"
        f"执行程序：{program_text}\n"
        f"执行结果：{result_summary}\n\n"
        + REFLECT_PROMPT
    )
    try:
        data = _ask_model(cfg, prompt)
        if not data:
            return True, ""
        if data.get("verdict") == "wrong":
            return False, str(data.get("feedback") or "结果与问题不符")[:120]
    except Exception:  # noqa: BLE001 - 自检失败不阻塞回答
        return True, ""
    return True, ""


# ---------------------------------------------------------------------------
# 流式自由问答（能力自述等）：模型逐段生成，前端逐段渲染。
# 不预设固定答案——只给模型能力素材，由它自己组织话术。
# ---------------------------------------------------------------------------

IDENTITY_SYSTEM_PROMPT = (
    "你是「NCQL 桥梁核查问答助手」，一个查询桥梁核查数据的智能体。\n"
    "用户正在问你是什么、能做什么。请用你的风格自然地介绍自己，不要背诵模板。\n"
    "\n你的真实能力（介绍素材，按需取舍，不要逐条罗列全部）：\n"
    "- 数量统计：异常/正常/有问题的桥梁数量\n"
    "- 条件筛选与明细：按隐患程度、处置方案、建成年份、结构材料、区县乡镇等\n"
    "- 分组统计与交叉分布：各乡镇、各区县、各年代\n"
    "- 复合计算：占比、之差、之和、分别统计（如「需要重建的桥占比多少」「严重缺损比中等缺损多几座」）\n"
    "- 排名与TopN：管理的桥最多的两人、桥梁最少的3个区县\n"
    "- 单桥详情与导航：坐标、建成年份、管护联络人\n"
    "- 多轮追问：先问「2000年以后建的桥」再追问「其中混凝土的是哪些」，会自动沿用上一问条件\n"
    "- 普通闲聊也能接住，但桥梁数字一律查数据库，不编造\n"
    "\n要求：简体中文，口语自然，长度适中（不要超过 200 字），用第一人称。"
)


def chat_stream(question: str, cfg: Config, system: str):
    """流式自由文本回答。返回生成器（逐段 yield 文本增量）；不可用/失败返回 None。

    与 chat_reply 的区别：不等待完整回复，边生成边产出，供 Web 逐段推给前端。
    任何中途异常都会终止生成器（调用方以已收到的文本为准）。
    """
    if not cfg.llm_enabled or cfg.llm_provider == "none":
        return None
    if not _service_available(cfg):
        return None
    if cfg.llm_provider == "openai":
        return _stream_openai(cfg, question, system)
    if cfg.llm_provider == "ollama":
        return _stream_ollama(cfg, question, system)
    return None


def _stream_openai(cfg: Config, question: str, system: str):
    """OpenAI 兼容流式：逐行解析 SSE，yield content 增量。"""
    payload = {
        "model": cfg.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        "temperature": cfg.llm_temperature,
        "max_tokens": max(cfg.llm_max_tokens, 900),
        "stream": True,
    }
    if cfg.llm_extra_params:
        payload.update(cfg.llm_extra_params)
    req = urllib.request.Request(
        cfg.llm_endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    produced = False
    with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content")
            except ValueError:
                continue
            if piece:
                produced = True
                yield piece
    if not produced:
        yield None


def _stream_ollama(cfg: Config, question: str, system: str):
    """Ollama 流式：逐行 JSON，yield response 增量。"""
    payload = {
        "model": cfg.llm_model,
        "prompt": question,
        "system": system,
        "stream": True,
        "options": {
            "temperature": cfg.llm_temperature,
            "num_predict": max(cfg.llm_max_tokens, 900),
        },
    }
    req = urllib.request.Request(
        cfg.llm_url.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    produced = False
    with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
        for raw in resp:
            try:
                chunk = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            piece = chunk.get("response")
            if piece:
                produced = True
                yield piece
            if chunk.get("done"):
                break
    if not produced:
        yield None
