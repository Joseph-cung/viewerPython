"""本地大模型兜底解析（Ollama）。

设计原则：
- 规则解析器（nlp.parse）始终是主路径；本模块只在规则"没有明确结果"时兜底。
- 大模型只输出受限的结构化 JSON，不接触数据库、不生成 SQL。
- 所有输出经白名单校验后才转成查询条件；字段/取值都来自训练索引或固定枚举。
- 任何异常（模型未启动、超时、输出非法）都静默降级回规则结果。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .db import Roles
from .nlp import OUT_OF_SCOPE_REPLY, Filter, QueryPlan

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_URL = "http://127.0.0.1:11434"
TIMEOUT = 20

SYSTEM_PROMPT = """你是 NCQL 桥梁核查数据的查询意图识别器。只输出 JSON，不要输出解释文字。
用户用中文提问，你把它翻译成下面的结构化字段。不确定或不属于本项目的字段一律留空或 null。

输出格式（所有键都必须出现）：
{
  "related": true/false,
  "intent": "count" | "list" | "group" | "detail" | "out_of_scope",
  "problem": "problem" | "normal" | null,
  "anomaly": true | false | null,
  "review": true | false | null,
  "district": "区县名" | null,
  "township": "乡镇名" | null,
  "bridge_name": "桥名" | null,
  "hidden_level": "数字" | null,
  "remedy_plan": "处置方案关键字" | null,
  "build_year": "四位年份" | null,
  "created_year": "四位年份" | null,
  "limit": 数字 | null,
  "recent": true | false
}

口径（务必严格区分，不要混用）：
- 异常/不正常/形变/沉降 = 有 InSAR 异常，anomaly=true。
- 正常/无异常/没异常 = 没有 InSAR 异常，anomaly=false。
- 有问题/隐患/病害/危险/风险/缺陷/损毁/不合格 = 隐患等级>=1，problem="problem"。
- 没有问题/无问题/无隐患/合格/已修复 = 隐患等级<1，problem="normal"。
- 已核查/已审核 = review=true；未核查/待核查/没有核查 = review=false。
- 问数量/多少个/几座 = intent="count"；按乡镇/区县统计/分布 = intent="group"；某座桥的详情/坐标/建成年份 = intent="detail"。

规则：
- 只有明确在问本项目的桥梁核查数据时 related 才为 true；天气、算术、闲聊等 related=false，intent="out_of_scope"。
- 区县名必须来自给定列表；桥名必须来自给定列表。
- 不要把"经纬度是多少"里的"多少"当成数量统计，问某座桥的属性时 intent="detail"。
"""


@dataclass
class LLMResult:
    plan: QueryPlan | None = None
    used: bool = False
    error: str = ""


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


def has_named_bridge(plan: QueryPlan) -> bool:
    """计划里是否锁定了具体桥名/编号（用于保护规则的精确匹配不被模型覆盖）。"""
    return any("桥梁名称" in f.label or "桥梁编号" in f.label for f in plan.filters)


def has_manager_filter(plan: QueryPlan) -> bool:
    """计划里是否锁定了具体管理人员（同样不允许模型改写）。"""
    return bool(plan.manager)


def needs_fallback(plan: QueryPlan) -> bool:
    """判断规则结果是否"相关但答不上来"，才需要大模型兜底。

    明确无关（out_of_scope）和已正确解释的概念问题（explain）不兜底，
    避免无谓地调用模型，也防止模型把无关问题误判成相关。
    """
    # 规则走了错别字模糊匹配，可能误伤（如“帮我统计一下桥”->“寺下桥”）
    if any("最接近" in n for n in plan.notes):
        return True
    # 注意：
    # - need_bridge / need_topic：规则的反问本身就是最合理的处理，不需要模型；
    # - 普通 list：模型对“异常有哪些/问题有哪些”判断不稳，会改错口径；
    # - count / group：规则覆盖完整，且模型可能算错口径。
    # 因此只有模糊匹配误伤才兜底，保证已有口径绝不被模型破坏。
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

    json_col = roles.json_column
    json_ok = bool(json_col and json_col.replace("_", "").isalnum())
    level = data.get("hidden_level")
    if level is not None and json_ok and str(level).isdigit():
        plan.filters.append(Filter(f"({json_col} ->> 'hiddenLevel') = %s", (str(level),), f"隐患等级={level}"))
        plan.problem = None
    remedy = data.get("remedy_plan")
    if remedy and json_ok and isinstance(remedy, str) and len(remedy) <= 12:
        plan.filters.append(Filter(f"({json_col} ->> 'remedyPlan') LIKE %s", (f"%{remedy}%",), f"处置方案含“{remedy}”"))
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

    if data.get("recent") is True and roles.time_column:
        if not limit:
            plan.limit = 10
        plan.order_by = "time_desc"

    if intent == "group":
        plan.group_by = roles.region_column or roles.city_column
        if not plan.group_by:
            plan.intent = "count"

    if not plan.filters and plan.problem is None and plan.anomaly is None and plan.review is None:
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
    context = (
        f"可选区县：{', '.join(idx.get('cities', [])[:30])}\n"
        f"可选桥名示例：{', '.join(idx.get('names', [])[:60])}\n"
    )
    prompt = SYSTEM_PROMPT + "\n" + context + "\n用户问题：" + question + "\n只输出 JSON："
    try:
        data = _ask_model(cfg, prompt)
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
) -> LLMResult:
    """规则结果不确定时调用本地模型；失败一律返回原规则结果。"""
    result = LLMResult()
    if not cfg.llm_enabled:
        return result
    if not needs_fallback(rule_plan):
        return result
    if not _service_available(cfg):
        result.error = "模型服务不可用"
        return result

    idx = index or {}
    context = (
        f"可选区县：{', '.join(idx.get('cities', [])[:30])}\n"
        f"可选乡镇示例：{', '.join(idx.get('regions', [])[:40])}\n"
        f"可选桥名示例：{', '.join(idx.get('names', [])[:80])}\n"
    )
    prompt = SYSTEM_PROMPT + "\n" + context + "\n用户问题：" + question + "\n只输出 JSON："

    try:
        data = _ask_model(cfg, prompt)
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
