"""本地大模型兜底解析（Ollama）。

设计原则：
- 规则解析器（nlp.parse）始终是主路径；本模块只在规则"没有明确结果"时兜底。
- 大模型只输出受限的结构化 JSON，不接触数据库、不生成 SQL。
- 所有输出经白名单校验后才转成查询条件；字段/取值都来自训练索引或固定枚举。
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
from .nlp import OUT_OF_SCOPE_REPLY, Filter, QueryPlan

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
  "district": "区县名" | null,
  "township": "乡镇名" | null,
  "village": "村名" | null,
  "bridge_name": "桥名" | null,
  "hidden_level": "数字" | null,
  "remedy_plan": "处置方案关键字" | null,
  "build_year": "四位年份" | null,
  "created_year": "四位年份" | null,
  "limit": 数字 | null,
  "recent": true | false,
  "group_dim": "township"|"district"|"hidden_level"|"remedy_plan"|"structure_type"|"material"|"build_decade"|"hidden_degree"|"review_state"|"anomaly_state"|"problem_state" | null,
  "count_at_least": 数字 | null,
  "count_more_than": 数字 | null
}

口径（务必严格区分，不要混用）：
- 异常/不正常/形变/沉降 = 有 InSAR 异常，anomaly=true。
- 正常/无异常/没异常 = 没有 InSAR 异常，anomaly=false。
- 有问题/隐患/病害/危险/风险/缺陷/损毁/不合格 = 隐患程度不是「无」（轻微/中等/严重缺损），problem="problem"。
- 没有问题/无问题/无隐患/完好/合格 = 隐患程度=「无」，problem="normal"。
- 能判断出具体隐患程度时优先填 hidden_degree（比 problem 更精确）；废弃/荒废/在用填 abandoned；材料、结构类型填对应标准值。
- 已核查/已审核 = review=true；未核查/待核查/没有核查 = review=false。
- 问数量/多少个/几座 = intent="count"；按乡镇/区县统计/分布 = intent="group"；某座桥的详情/坐标/建成年份 = intent="detail"。
- 按 XX 统计/XX 分布/各 XX 有多少 = intent="group"，group_dim 填对应维度：乡镇=township、区县/地区=district、隐患等级=hidden_level、处置方案=remedy_plan、结构类型=structure_type、结构材料=material、建成年代=build_decade、隐患程度=hidden_degree、核查状态=review_state、异常状态=anomaly_state、问题状态=problem_state。
- 「拥有超过N个桥梁的乡镇/区县」「桥梁数量多于N的XX」= intent="group" + group_dim + count_more_than=N；「至少N个/不少于N个」= count_at_least=N。这类问法不需要其他筛选条件。

规则：
- **默认假设用户在问本项目数据**。数据库字段包括：桥名、桥梁编号、村、乡镇、县市区、地理位置、管护联络人、联系电话、经纬度、建设年份、隐患等级、处置方案、结构类型/材料等。用户提到具体桥名/人名/村名/乡镇/区县时，一律 related=true，把实体填进对应字段（村→village、镇/乡→township、县/市/区→district）。
- 例：「北斗村在哪个镇」= intent="group"，group_dim="township"，village="北斗村"（查该村的桥梁分布在哪些乡镇，直接回答归属）；「XX村属于哪个县」= intent="group"，group_dim="district"，village="XX村"。**用户问什么字段，就按什么字段分组/查询，答案必须是问的那个字段，不要答成桥梁清单。**
- 「肖中明管哪些桥」= 桥梁相关人员问题，related=true。
- 只有明确与桥梁核查数据无关的（天气、算术、写诗作文、纯闲聊、其他领域专业问题）才 related=false，intent="out_of_scope"。
- 区县名必须来自给定列表；桥名必须来自给定列表。
- remedy_plan 只能从「可选处置方案」里原样挑一个，挑不到就填 null，绝不要自己造词。
- 不要把"经纬度是多少"里的"多少"当成数量统计，问某座桥的属性时 intent="detail"。
"""


@dataclass
class LLMResult:
    plan: QueryPlan | None = None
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


def _ask_ollama(cfg: Config, prompt: str) -> dict[str, Any] | None:
    """Ollama 原生 /api/generate。"""
    payload = {
        "model": cfg.llm_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": cfg.llm_temperature,
            "num_predict": cfg.llm_max_tokens,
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


def _ask_openai(cfg: Config, prompt: str) -> dict[str, Any] | None:
    """OpenAI 兼容 /v1/chat/completions（vLLM / LM Studio / Xinference / 云端 API）。"""
    payload = {
        "model": cfg.llm_model,
        "messages": [
            {"role": "system", "content": "你只输出一个 JSON 对象，不要输出解释文字，不要用代码块包裹。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.llm_temperature,
        "max_tokens": cfg.llm_max_tokens,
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


def _ask_model(cfg: Config, prompt: str) -> dict[str, Any] | None:
    """按 provider 调用模型，返回解析后的 JSON 对象。"""
    if cfg.llm_provider == "openai":
        return _ask_openai(cfg, prompt)
    if cfg.llm_provider == "ollama":
        return _ask_ollama(cfg, prompt)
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
    if review is True and roles.review_column:
        plan.review = True
    elif review is False and roles.review_column:
        plan.review = False

    idx = index or {}
    district = _pick(data.get("district"), idx.get("cities", []))
    township = _pick(data.get("township"), idx.get("regions", []))
    bridge = _pick(data.get("bridge_name"), idx.get("names", []))

    if bridge and roles.name_expr != "NULL":
        plan.filters.append(Filter(f"{roles.name_expr} LIKE %s", (f"%{bridge}%",), f"桥梁名称含“{bridge}”"))
        plan.intent = "detail"
    if district:
        prefix = next((p for p, d in idx.get("city_prefixes", {}).items() if d == district), None)
        if prefix and roles.code_column and roles.region_column:
            plan.filters.append(
                Filter(
                    f"({roles.region_column} LIKE %s OR {roles.code_column} LIKE %s)",
                    (f"{district}%", f"%-{prefix}%"),
                    f"地区={district}（含编号前缀{prefix}）",
                )
            )
        elif roles.region_column:
            plan.filters.append(Filter(f"{roles.region_column} LIKE %s", (f"{district}%",), f"地区={district}"))
    if township and roles.region_column:
        plan.filters.append(Filter(f"{roles.region_column} LIKE %s", (f"%{township}%",), f"乡镇含“{township}”"))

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
    remedy = data.get("remedy_plan")
    allowed_remedy = idx.get("remedy_plans") or []
    if remedy and json_ok and isinstance(remedy, str) and len(remedy) <= 12:
        # 只接受库里真实存在的方案值，否则模型会把「马上修」这类口语当成字段值
        if not allowed_remedy or remedy in allowed_remedy:
            plan.filters.append(
                Filter(f"({json_col} ->> 'remedyPlan') LIKE %s", (f"%{remedy}%",), f"处置方案含“{remedy}”")
            )
            # 方案比「有问题」更精确，两者叠加会把结果筛空（如「哪些桥需要马上修」）
            plan.problem = None
    # ---- 字典化字段：值必须经 vocab 归一到标准值，映射不上的一律丢弃 ----
    abandoned = data.get("abandoned")
    if abandoned is not None:
        from .vocab import normalize as _norm
        normed = _norm(abandoned, "abandoned")
        if normed == "true":
            plan.abandoned = True
        elif normed == "false":
            plan.abandoned = False

    json_col = roles.json_column
    json_ok = bool(json_col and json_col.replace("_", "").isalnum())
    from .vocab import normalize as _norm_value
    for key, json_key, label in (
        ("hidden_degree", "hiddenDegree", "隐患程度"),
        ("material", "material", "结构材料"),
        ("structure_type", "structureType", "结构类型"),
    ):
        value = data.get(key)
        if not (value and json_ok):
            continue
        std = _norm_value(value, key)
        if std:
            plan.filters.append(Filter(f"({json_col} ->> '{json_key}') = %s", (std,), f"{label}={std}"))
            if key == "hidden_degree":
                # 具体程度比「有问题」口径更精确，两者叠加会把结果筛空
                plan.problem = None

    build_year = data.get("build_year")
    if build_year and json_ok and re_fullmatch_year(build_year):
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

    if (
        intent != "group"
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and plan.abandoned is None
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
    from .vocab import prompt_text as _vocab_text
    context = (
        f"可选区县：{', '.join(idx.get('cities', [])[:30])}\n"
        f"可选桥名示例：{', '.join(idx.get('names', [])[:60])}\n"
        "\n字段字典（口语词必须映射到下面的标准字段与标准值）：\n"
        f"{_vocab_text()}\n"
    )
    prompt = SYSTEM_PROMPT + "\n" + context + "\n用户问题：" + question + "\n只输出 JSON："
    try:
        started = time.perf_counter()
        result.attempted = True
        data = _ask_model(cfg, prompt)
        result.elapsed = time.perf_counter() - started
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
    from .vocab import prompt_text as _vocab_text
    context = (
        f"可选区县：{', '.join(idx.get('cities', [])[:30])}\n"
        f"可选乡镇示例：{', '.join(idx.get('regions', [])[:40])}\n"
        f"可选桥名示例：{', '.join(idx.get('names', [])[:80])}\n"
        f"可选处置方案：{', '.join(idx.get('remedy_plans', [])[:20]) or '（无）'}\n"
        "\n字段字典（口语词必须映射到下面的标准字段与标准值）：\n"
        f"{_vocab_text()}\n"
    )
    prompt = SYSTEM_PROMPT + "\n" + context + "\n用户问题：" + question + "\n只输出 JSON："

    try:
        started = time.perf_counter()
        result.attempted = True
        data = _ask_model(cfg, prompt)
        result.elapsed = time.perf_counter() - started
        if not data:
            result.error = "模型无输出"
            return result
        plan = _to_plan(data, cfg, roles, idx)
        if plan is None:
            result.error = "模型输出未通过校验"
            return result
        plan.raw = question
        plan.notes.append("由本地模型辅助理解")
        result.plan = plan
        result.used = True
    except Exception as exc:  # noqa: BLE001 - 兜底必须吞掉所有异常
        result.error = f"{type(exc).__name__}: {exc}"[:120]
    return result
