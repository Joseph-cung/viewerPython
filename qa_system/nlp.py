"""中文问句 -> 结构化查询计划（只做规则解析，不把用户输入拼进 SQL）。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Sequence

from .config import Config
from .db import Roles


@dataclass
class Filter:
    sql: str
    params: tuple[Any, ...]
    label: str


@dataclass
class QueryPlan:
    intent: str = "list"          # list / count / group / detail / all
    problem: str | None = None    # problem / normal / None
    review: bool | None = None    # True=已核查, False=未核查, None=不限制
    anomaly: bool | None = None   # True=有 InSAR 异常, False=无异常, None=不限制
    manager: str | None = None    # 管护联络人 / 负责人（来自 important_target）
    filters: list[Filter] = field(default_factory=list)
    group_by: str | None = None
    order_by: str | None = None
    limit: int = 50
    raw: str = ""
    notes: list[str] = field(default_factory=list)

    def describe(self, include_intent: bool = True) -> str:
        bits = []
        if self.review is True:
            bits.append("只看已核查桥梁")
        elif self.review is False:
            bits.append("只看未核查桥梁")
        if self.anomaly is True:
            bits.append("只看异常桥梁")
        elif self.anomaly is False:
            bits.append("只看无异常桥梁")
        elif self.problem == "problem":
            bits.append("只看有问题的桥梁")
        elif self.problem == "normal":
            bits.append("只看无问题的桥梁")
        if self.manager:
            bits.append(f"管理人员={self.manager}")
        bits.extend(f.label for f in self.filters)
        if self.group_by:
            bits.append(f"按 {self.group_by} 分组")
        if self.order_by == "time_desc" and self.intent != "count":
            bits.append("按最新排序")
        if include_intent:
            if self.intent == "count":
                bits.append("统计数量")
            elif self.intent == "group":
                bits.append("分组统计")
            elif self.intent == "detail":
                bits.append("查单座桥梁详情")
        return "；".join(bits) or "列出桥梁记录"


OUT_OF_SCOPE_REPLY = "我还在学习中，请不要问与本项目无关的问题。"
CONCEPT_EXPLAIN_REPLY = (
    "这几个口径不一样：\n"
    "· 异常/不正常：fields 里有 insarImage（InSAR 形变异常），当前 1637 座。\n"
    "· 正常/无异常：没有 insarImage，当前 314 座。\n"
    "· 有问题/隐患：hiddenLevel ≥ 1，当前 14 座。\n"
    "· 没有问题/无隐患：hiddenLevel < 1，当前 1937 座。\n"
    "· 未核查：review 不在 1/2 中，当前 0 座；已核查 1951 座。"
)
NEED_BRIDGE_REPLY = "请告诉我是哪座桥，例如“鸭婆桥的经纬度是多少”“马市杰桥的坐标”。"
NEED_TOPIC_REPLY = "请说明想统计什么，例如“有问题的桥梁有多少个”“异常的桥梁有哪些”。"

DOMAIN_KEYWORDS = (
    "桥", "ncql", "quick_reporting", "核查", "隐患", "病害", "危险", "险情",
    "处置", "加固", "拆除", "重建", "上报", "报表", "项目", "记录", "数据",
    "台账", "清单", "位置", "坐标", "经纬度",
)

_COUNT_RE = re.compile(r"多少|几座|几条|几个|数量|总数|个数|count|共计|合计", re.I)
_GROUP_RE = re.compile(r"分组|分布|各区县|各乡镇|各地区|各市|各县|每个区县|每个乡镇|按.{0,8}(统计|分组|分布)")
# “正常/无异常”按 InSAR 异常口径；“没问题/无隐患”才按隐患等级口径
_NORMAL_ANOMALY_RE = re.compile(r"无异常|没有异常|没异常|未发现异常|不存在异常|非异常|排除异常|(?<!不)正常|无沉降|无形变")
_NORMAL_PROBLEM_RE = re.compile(r"没问题|没有问题|无问题|无隐患|没有隐患|(?<!不)合格|已修复|无病害|消除了")
_REVIEW_DONE_RE = re.compile(r"已核查|已审核|已复核|核查过|审核过|复核过|完成核查|完成审核|核查完成")
_REVIEW_NOT_RE = re.compile(r"未核查|没核查|没有核查|尚未核查|待核查|待审核|未审核|没审核|未复核|没复核|未核查过|未进行核查")
_ANOMALY_RE = re.compile(r"异常|不正常|形变|沉降|insar|遥感|疑似|形变点", re.I)
_PROBLEM_RE = re.compile(r"问题|隐患|病害|危险|不合格|风险|故障|损毁|缺陷|险情")
_DETAIL_RE = re.compile(r"详情|详细信息|具体情况|基本情况|有什么问题|有何问题|有什么隐患|有什么病害|怎么样|吗$|呢$")
_ATTRIBUTE_RE = re.compile(
    r"经纬度|坐标|在哪|位置|地址|建成年代|隐患等级|处置方案|处置进度|结构类型|材料|桥梁类型|照片|状态|信息|"
    r"管理人|管理人员|负责人|管理员|管护人|管养人|管护联络人|联络人|联系人|联系电话|谁管理|由谁管理|谁来管理"
)
# 这些属性必须知道具体桥名/编号才能回答；隐患等级/处置方案/建成年代本身可以筛选
_BRIDGE_REQUIRED_ATTR_RE = re.compile(
    r"经纬度|坐标|在哪(?![些个])|位置|地址|照片|基本情况|详细信息|详情|"
    r"管理人|管理人员|负责人|管理员|管护人|管养人|管护联络人|联络人|联系人|联系电话|谁管理|由谁管理|谁来管理"
)
_DETAIL_PROBLEM_RE = re.compile(r"有什么问题|有何问题|有什么隐患|有什么病害")
_RECENT_RE = re.compile(r"最近|最新|近期|新录入|新增")
_LIMIT_RE = re.compile(r"(?:前|最近|最新|top)\s*(\d+)\s*(?:条|座|个|个)?", re.I)

# 不带“桥”字但明显在问本项目统计口径时，也要放行范围守卫：
# 「正常数量有多少个」「异常有哪些」「有多少个问题」等。
_STATUS_WORDS = r"(?:正常|无异常|异常|不正常|问题|隐患|病害|核查|未核查|已核查|形变|沉降|insar)"
_METRIC_WORDS = r"(?:多少|几座|几条|几个|数量|总数|个数|统计|分布|有哪些|清单|记录|情况)"
_DOMAIN_STATUS_METRIC_RE = re.compile(_STATUS_WORDS + r".{0,8}" + _METRIC_WORDS, re.I)
_DOMAIN_METRIC_STATUS_RE = re.compile(_METRIC_WORDS + r".{0,8}" + _STATUS_WORDS, re.I)

# 具体属性筛选 / 口语化查询
_GENERIC_BRIDGE_QUERY_RE = re.compile(
    r"^(查一下|查查|看一下|看看|找一下|查询|统计|列出|显示|帮我统计一下|帮我查一下|请查一下)?"
    r"(桥|桥梁)(有哪些|列表|清单|数据|记录)?$"
)
_CONCEPT_EXPLAIN_RE = re.compile(r"((?:问题|隐患).{0,10}(?:异常)|(?:异常).{0,10}(?:问题|隐患)).{0,10}(?:区别|不同|区分|什么意思)")
_HIDDEN_LEVEL_RE = re.compile(r"隐患等级\s*(?:为|是|等于|=)?\s*(\d+)")
_REMEDY_PLAN_RE = re.compile(r"处置方案\s*(?:是|为|等于)?\s*([^的，,。]{2,12})")
_REMEDY_VALUE_RE = re.compile(r"(拆除重建|加固|维修|封闭|限载|重建)的桥")
_BUILD_YEAR_RE = re.compile(r"(?:建成年代|建成年份|建于)\s*(\d{4})|(\d{4})年建成")
_CREATED_YEAR_RE = re.compile(r"(20\d{2})年(?!建成|建成年|建设)")
_VAGUE_ACTION_RE = re.compile(r"统计|查询|查一下|查查|看一下|找一下")

# 管理人员/负责人问句：如“凌新辉管理了哪些桥梁”“由肖秋明负责的桥有哪些”。
# 这些是业务实体（人名），不能当成桥名模糊匹配，也不能让自由文本进 SQL。
_MANAGE_VERB = r"(?:管理|负责|管护|管养|维护|监管|值守)"
_MANAGER_OF_BRIDGE_RE = re.compile(
    rf"(?:由|是)?(?P<name>[\u4e00-\u9fff]{{2,8}}){_MANAGE_VERB}(?:了|过)?"
    r"(?:哪些|那些|什么|啥|所有|的|多少座|多少个|几座|几条|几个)?(?:桥梁|桥|农桥)"
)
_MANAGER_BRIDGE_IS_RE = re.compile(
    r"(?:哪些|那些|什么|所有)?(?:桥梁|桥|农桥)(?:是|由)?"
    rf"(?P<name>[\u4e00-\u9fff]{{2,8}}){_MANAGE_VERB}(?:的)?"
)
_MANAGER_IS_OF_BRIDGE_RE = re.compile(
    rf"(?P<name>[\u4e00-\u9fff]{{2,8}})(?:是|为)(?:哪些|那些|什么|所有)?(?:桥梁|桥|农桥)的"
    r"(?:管理人|管理人员|负责人|管护人|管理员)"
)
_PERSON_PREFIX_RE = re.compile(
    r"^(?:请问|请帮我|帮我|请查询|查询一下|请查一下|查一下|查询|查查|看一下|看看|"
    r"统计一下|统计|列出|显示|找一下|找出|请|由|是|为|哪些|那些|所有)+"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", text).lower()


def _longest_match(text: str, candidates: Sequence[str]) -> str | None:
    found = [c for c in candidates if c and len(c) >= 2 and c.lower() in text]
    return max(found, key=len) if found else None


def _levenshtein(a: str, b: str) -> int:
    """编辑距离，用于容忍错别字（如 鸭颇桥 -> 鸭婆桥）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fuzzy_match(text: str, candidates: Sequence[str], max_dist: int = 1) -> str | None:
    """在问句中滑动窗口，找编辑距离最近（且足够长）的桥梁名。"""
    best: str | None = None
    best_len, best_dist = 0, max_dist + 1
    for name in candidates:
        n = len(name)
        if n < 3 or n > 20 or n > len(text):
            continue
        for i in range(len(text) - n + 1):
            dist = _levenshtein(name, text[i:i + n])
            if dist > max_dist:
                continue
            if n > best_len or (n == best_len and dist < best_dist):
                best, best_len, best_dist = name, n, dist
    return best


def _clean_person_name(raw: str) -> str | None:
    """去掉问句前缀，保留人名部分；拒绝明显不是人名的词。"""
    name = _PERSON_PREFIX_RE.sub("", (raw or "").strip())
    if not (2 <= len(name) <= 8):
        return None
    if not re.fullmatch(r"[\u4e00-\u9fff]{2,8}", name):
        return None
    if name in {"桥梁", "桥名", "管理", "负责", "人员", "我们", "他们", "你们", "哪个", "哪些", "那些"}:
        return None
    return name


def _extract_manager_name(q: str) -> str | None:
    """从“某人管理/负责哪些桥梁”类问句里提取人名；提取不到就返回 None。"""
    for pattern in (_MANAGER_OF_BRIDGE_RE, _MANAGER_BRIDGE_IS_RE, _MANAGER_IS_OF_BRIDGE_RE):
        for match in pattern.finditer(q):
            name = _clean_person_name(match.group("name"))
            if name:
                return name
    return None


def _is_related(q: str, index: dict[str, Any] | None) -> bool:
    """判断是否属于本项目范围：出现领域关键词，或命中训练索引中的桥名/编号/区域。"""
    if any(keyword in q for keyword in DOMAIN_KEYWORDS):
        return True
    if _DOMAIN_STATUS_METRIC_RE.search(q) or _DOMAIN_METRIC_STATUS_RE.search(q):
        return True
    if _extract_manager_name(q):
        return True
    idx = index or {}
    for key in ("names", "codes", "regions", "cities"):
        if _longest_match(q, idx.get(key, [])):
            return True
    return False


def _parse_rules(question: str, cfg: Config, roles: Roles, index: dict[str, Any] | None) -> QueryPlan:
    q = _normalize(question)
    plan = QueryPlan(raw=question)

    if not q or not _is_related(q, index):
        plan.intent = "need_topic" if q and _VAGUE_ACTION_RE.search(q) else "out_of_scope"
        # 规则不认识时，让本地模型判断是否为项目新问法（避免误拒）
        from .llm import fallback_unknown

        fb = fallback_unknown(question, cfg, roles, index)
        if fb.used and fb.plan is not None:
            return fb.plan
        return plan

    # 概念解释类问题（问题/隐患 vs 异常）直接给口径说明，不查数据
    if _CONCEPT_EXPLAIN_RE.search(q):
        plan.intent = "explain"
        return plan

    # 1) 意图
    if _COUNT_RE.search(q) and not _GROUP_RE.search(q):
        plan.intent = "count"
    elif _GROUP_RE.search(q):
        plan.intent = "group"
    elif _DETAIL_RE.search(q):
        plan.intent = "detail"
    else:
        plan.intent = "list"

    # 2) 核查状态 / 问题标记 / 异常标记
    if _REVIEW_NOT_RE.search(q):
        plan.review = False
    elif _REVIEW_DONE_RE.search(q):
        plan.review = True
    elif _ANOMALY_RE.search(q):
        plan.anomaly = not bool(_NORMAL_ANOMALY_RE.search(q))
    elif _NORMAL_ANOMALY_RE.search(q):
        plan.anomaly = False
    elif _NORMAL_PROBLEM_RE.search(q):
        plan.problem = "normal"
    elif _PROBLEM_RE.search(q):
        plan.problem = "problem"

    # 2.5) 管理人员 / 负责人：如「凌新辉管理了哪些桥梁」。
    # 人名走参数绑定，不依赖桥名索引，否则查不到的人会被误当成泛问返回全量记录。
    manager_name = _extract_manager_name(q)
    if manager_name:
        plan.manager = manager_name
        # “某人管理的桥梁有什么问题”是筛问题，不是查单座桥详情
        if _DETAIL_PROBLEM_RE.search(q) or re.search(r"(?:哪些|什么|啥)问题", q):
            plan.problem = "problem"
            plan.anomaly = None
            plan.review = None
            plan.intent = "list"

    # 3) 实体匹配：桥梁名 / 编号 / 区域 / 城市（只从训练索引中取，避免自由文本入 SQL）
    idx = index or {}
    name = _longest_match(q, idx.get("names", []))
    code = _longest_match(q, idx.get("codes", []))
    # 容忍错别字：鸭颇桥 -> 鸭婆桥。但“查一下桥”“最近10座”这类不能误匹配到桥名
    if (
        not name and not code and "桥" in q
        and plan.intent not in {"count", "group"}
        and not _GENERIC_BRIDGE_QUERY_RE.fullmatch(q)
        and not re.search(r"\d", q)
    ):
        name = _fuzzy_match(q, idx.get("names", []))
        if name:
            plan.notes.append(f"未精确匹配到桥梁，已按最接近的“{name}”查询")
    region = _longest_match(q, idx.get("regions", []))
    city = _longest_match(q, idx.get("cities", []))

    if code and roles.code_expr != "NULL":
        plan.filters.append(Filter(f"{roles.code_expr} = %s", (code,), f"桥梁编号={code}"))
    elif name and roles.name_expr != "NULL":
        plan.filters.append(Filter(f"{roles.name_expr} LIKE %s", (f"%{name}%",), f"桥梁名称含“{name}”"))
        plan.intent = "detail" if plan.intent == "list" else plan.intent

    if region and roles.region_column:
        plan.filters.append(Filter(f"{roles.region_column} = %s", (region,), f"区域={region}"))
    elif city and roles.city_column:
        plan.filters.append(Filter(f"{roles.city_column} = %s", (city,), f"城市={city}"))
    elif city and roles.region_column:
        # 部分记录地址被错填到别的区县，编号前缀才是可靠归属：
        # 地址前缀或编号前缀命中其一即可（如石峰区 = 地址“石峰区%”或编号“NCQL-QR-SF%”）
        prefix = next(
            (p for p, d in idx.get("city_prefixes", {}).items() if d == city),
            None,
        )
        if prefix and roles.code_column:
            code_col = roles.code_column
            plan.filters.append(
                Filter(
                    f"({roles.region_column} LIKE %s OR {code_col} LIKE %s)",
                    (f"{city}%", f"%-{prefix}%"),
                    f"地区={city}（含编号前缀{prefix}）",
                )
            )
        else:
            plan.filters.append(Filter(f"{roles.region_column} LIKE %s", (f"{city}%",), f"地区={city}"))

    # 只问属性却没说是哪座桥时，先反问，不要给一堆无关记录。
    # 已锁定管理人员时（如“凌新辉是哪些桥的管理人”）不算缺少桥梁。
    if _BRIDGE_REQUIRED_ATTR_RE.search(q) and not (name or code) and not manager_name:
        plan.intent = "need_bridge"
        return plan

    # 问某座桥的经纬度/位置等属性时，即使出现“是多少”也按详情查询
    if (name or code) and _ATTRIBUTE_RE.search(q):
        plan.intent = "detail"

    # “某桥有什么问题”是查单桥详情，不应再把它当成“只看问题桥梁”的筛选条件
    if (name or code) and plan.intent == "detail" and _DETAIL_PROBLEM_RE.search(q):
        plan.problem = None
        plan.anomaly = None
        plan.review = None

    # 隐患等级 / 处置方案 / 建成年代 / 创建年份 的精确筛选
    json_col = roles.json_column
    json_ok = bool(json_col and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", json_col))

    m = _HIDDEN_LEVEL_RE.search(q)
    if m and json_ok:
        plan.filters.append(Filter(f"({json_col} ->> 'hiddenLevel') = %s", (m.group(1),), f"隐患等级={m.group(1)}"))
        plan.problem = None

    m = _REMEDY_PLAN_RE.search(q)
    remedy = m.group(1) if m else None
    if not remedy:
        m = _REMEDY_VALUE_RE.search(q)
        remedy = m.group(1) if m else None
    if remedy and json_ok and not re.search(r"什么|哪些|怎么|如何|情况|有没有|没有", remedy):
        plan.filters.append(Filter(f"({json_col} ->> 'remedyPlan') LIKE %s", (f"%{remedy}%",), f"处置方案含“{remedy}”"))

    m = _BUILD_YEAR_RE.search(q)
    build_year = (m.group(1) or m.group(2)) if m else None
    if build_year and json_ok:
        plan.filters.append(Filter(f"({json_col} ->> 'buildYear') LIKE %s", (f"%{build_year}%",), f"建成年代={build_year}"))

    m = _CREATED_YEAR_RE.search(q)
    if m and roles.time_column and not build_year:
        plan.filters.append(Filter(f"CAST({roles.time_column} AS TEXT) LIKE %s", (f"{m.group(1)}%",), f"创建年份={m.group(1)}"))

    # 4) 时间 / 条数
    m = _LIMIT_RE.search(q)
    if _RECENT_RE.search(q) or m:
        plan.limit = int(m.group(1)) if m else 10
        if roles.time_column:
            plan.order_by = "time_desc"
        else:
            plan.notes.append("未识别到时间字段，无法按时间排序")
    elif plan.intent == "list":
        plan.limit = 50
    elif plan.intent == "group":
        plan.limit = 500

    # 5) 分组字段
    if plan.intent == "group":
        plan.group_by = roles.region_column or roles.city_column
        if not plan.group_by:
            plan.notes.append("未识别到区域字段，改为普通数量统计")
            plan.intent = "count"

    if plan.review is not None and not roles.review_column:
        plan.notes.append("未识别到核查状态字段，已忽略“核查”条件；请用 QA_REVIEW_COLUMN 指定")
        plan.review = None

    if plan.anomaly is not None and not roles.anomaly_expr:
        plan.notes.append("未识别到异常标记字段，已忽略“异常/正常”条件")
        plan.anomaly = None

    if not (roles.problem_expr or roles.problem_column) and plan.problem:
        plan.notes.append("未能自动识别问题标记列，已忽略“有问题”条件；请用 QA_PROBLEM_COLUMN 指定")
        plan.problem = None

    return plan


def parse(question: str, cfg: Config, roles: Roles, index: dict[str, Any] | None) -> QueryPlan:
    """规则优先；规则不确定时由本地大模型兜底（数字仍由 SQL 计算）。"""
    plan = _parse_rules(question, cfg, roles, index)
    from .llm import fallback, has_manager_filter, has_named_bridge

    # 规则已锁定桥名/编号或管理人员时，不允许模型把它换成别的解读
    # （如“鸭颇桥有什么问题”规则按错别字匹配到鸭婆桥，模型却可能当成全表“有问题”筛选）
    rule_has_bridge = has_named_bridge(plan)
    rule_has_manager = has_manager_filter(plan)
    fb = fallback(question, plan, cfg, roles, index)
    if fb.used and fb.plan is not None:
        if rule_has_bridge and not has_named_bridge(fb.plan):
            return plan
        if rule_has_manager and not has_manager_filter(fb.plan):
            return plan
        return fb.plan
    return plan
