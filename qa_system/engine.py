"""查询计划 -> 参数化 SQL -> 执行 -> 中文回答。"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from .config import Config
from .db import (
    IMPORTANT_CODE_KEY,
    IMPORTANT_MANAGER_KEY,
    Roles,
    problem_condition,
    review_condition,
)
from .nlp import (
    CONCEPT_EXPLAIN_REPLY,
    NEED_BRIDGE_REPLY,
    NEED_TOPIC_REPLY,
    OUT_OF_SCOPE_REPLY,
    QueryPlan,
)


def _json_code_key(cfg: Config) -> str:
    """桥梁编号在 fields JSON 中的键名；只允许安全标识符，否则回退默认值。"""
    key = cfg.json_code_key or "bridgeCode"
    return key if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) else "bridgeCode"


def _important_join(cfg: Config, roles: Roles) -> tuple[str, list[Any]]:
    """按桥梁编号一次关联 important_target，供详情/列表补充属性。"""
    if not cfg.important_table or not roles.json_column:
        return "", []
    join_sql = (
        " LEFT JOIN LATERAL ("
        f"SELECT i.fields AS imp_data FROM {cfg.important_table} i "
        f"WHERE i.{cfg.project_column} = %s "
        f"AND i.fields ->> '{IMPORTANT_CODE_KEY}' = (q.{roles.json_column} ->> '{_json_code_key(cfg)}') "
        "LIMIT 1) imp ON TRUE"
    )
    return join_sql, [cfg.project_code]


def _manager_condition(cfg: Config, roles: Roles, manager: str) -> tuple[str, list[Any]]:
    """管护人筛选：优先使用 important_target 的“管护联络人”。"""
    if not roles.json_column:
        return "", []
    fallback = f"(q.{roles.json_column} ->> 'managerName') = %s"
    if not cfg.important_table:
        return fallback, [manager]

    code_expr = f"(q.{roles.json_column} ->> '{_json_code_key(cfg)}')"
    condition = (
        f"({code_expr} IN ("
        f"SELECT i.fields ->> '{IMPORTANT_CODE_KEY}' FROM {cfg.important_table} i "
        f"WHERE i.{cfg.project_column} = %s "
        f"AND i.fields ->> '{IMPORTANT_MANAGER_KEY}' = %s"
        f") OR {fallback})"
    )
    return condition, [cfg.project_code, manager, manager]


def build_query(plan: QueryPlan, cfg: Config, roles: Roles) -> tuple[str, list[Any]]:
    """生成 SQL 与参数。用户输入一律走参数绑定，不进入 SQL 文本。"""
    where = [f"q.{cfg.project_column} = %s"]
    params: list[Any] = [cfg.project_code]

    if plan.manager:
        condition, extra = _manager_condition(cfg, roles, plan.manager)
        if condition:
            where.append(f"({condition})")
            params.extend(extra)

    for item in plan.filters:
        where.append(f"({item.sql})")
        params.extend(item.params)

    if plan.review is not None:
        condition, extra = review_condition(roles, cfg, reviewed=plan.review)
        if condition:
            where.append(f"({condition})")
            params.extend(extra)

    if plan.anomaly is not None and roles.anomaly_expr:
        condition = roles.anomaly_expr if plan.anomaly else f"(NOT {roles.anomaly_expr})"
        where.append(f"({condition})")
    elif plan.problem:
        condition, extra = problem_condition(roles, cfg, positive=(plan.problem == "problem"))
        if condition:
            where.append(f"({condition})")
            params.extend(extra)

    where_sql = " AND ".join(where)
    table = cfg.table
    name = roles.name_expr
    code = roles.code_expr
    region = roles.region_column or "NULL"
    city = roles.city_column or "NULL"
    time = roles.time_column or "NULL"

    if plan.intent == "count":
        sql = f"SELECT COUNT(*) AS total FROM {table} q WHERE {where_sql}"
        return sql, params

    if plan.intent == "group":
        source = roles.region_column or roles.city_column
        group_expr = f"COALESCE({source}::text, '未知')"
        sql = (
            f"SELECT {group_expr} AS label, COUNT(*) AS total "
            f"FROM {table} q WHERE {where_sql} "
            f"GROUP BY {group_expr} ORDER BY total DESC LIMIT %s"
        )
        return sql, params + [plan.limit]

    order_sql = (
        f" ORDER BY q.{roles.time_column} DESC"
        if (plan.order_by == "time_desc" and roles.time_column) else ""
    )
    join_sql, join_params = _important_join(cfg, roles)

    if plan.intent == "detail":
        # 单桥详情：返回整行，并把坐标转成可读文本；同时补充 important_target 属性。
        coord_expr = f"ST_AsText(q.{roles.coordinate_column})" if roles.coordinate_column else "NULL"
        imp_select = ""
        if join_sql:
            imp_expr = (
                "imp.imp_data ->> '管护联络人' AS imp_manager, "
                "imp.imp_data ->> '联络电话' AS imp_phone, "
                "imp.imp_data ->> '村' AS imp_village, "
                "imp.imp_data ->> '乡镇' AS imp_town, "
                "imp.imp_data ->> '县市区' AS imp_county, "
                "imp.imp_data ->> '地理位置' AS imp_location, "
                "imp.imp_data ->> '建设年份' AS imp_build_year, "
                "imp.imp_data ->> '整治方案' AS imp_remedy_plan, "
                "imp.imp_data ->> '整治进度' AS imp_remedy_progress, "
                "imp.imp_data ->> '整治预算' AS imp_remedy_budget, "
                "imp.imp_data ->> '隐患程度' AS imp_hidden_degree, "
                "imp.imp_data ->> '结构材料' AS imp_material, "
                "imp.imp_data ->> '结构类型' AS imp_structure, "
                "imp.imp_data ->> '交通系统桥梁' AS imp_traffic, "
                "imp.imp_data ->> '是否废弃' AS imp_abandoned, "
                "imp.imp_data ->> '问题描述' AS imp_problem_desc"
            )
            imp_select = f", {imp_expr}"
        sql = (
            f"SELECT q.*, {coord_expr} AS coordinate{imp_select} "
            f"FROM {table} q{join_sql} WHERE {where_sql}{order_sql} LIMIT %s"
        )
        return sql, join_params + params + [plan.limit]

    sql = (
        f"SELECT {code} AS code, {name} AS name, {region} AS region, "
        f"{city} AS city, {time} AS ts "
        f"FROM {table} q{join_sql} WHERE {where_sql}{order_sql} LIMIT %s"
    )
    return sql, join_params + params + [plan.limit]


def to_sqlite(sql: str) -> str:
    """把生成的 PostgreSQL SQL 转成演示用 SQLite 方言。"""
    sql = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*->>\s*'([^']+)'", r"json_extract(\1, '$.\2')", sql)
    sql = re.sub(r"\bST_AsText\(([A-Za-z_][A-Za-z0-9_.]*)\)", r"\1", sql)
    sql = sql.replace("::text", "")
    sql = sql.replace("BTRIM(", "TRIM(")
    sql = sql.replace("%s", "?")
    return sql


def execute(conn, sql: str, params: Sequence[Any], dialect: str = "postgres") -> tuple[list[str], list[tuple]]:
    if dialect == "sqlite":
        sql = to_sqlite(sql)
        params = tuple(params)
    cur = conn.cursor()
    try:
        cur.execute(sql, params)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    finally:
        cur.close()
    return columns, rows


def _text(value: Any) -> str:
    if value is None:
        return "-"
    text = str(value).strip()
    return text or "-"


def format_answer(plan: QueryPlan, columns: list[str], rows: list[tuple], cfg: Config) -> str:
    if plan.intent == "count":
        total = rows[0][0] if rows else 0
        detail = plan.describe(include_intent=False)
        return f"共 {total} 座。" if detail == "列出桥梁记录" else f"{detail}，共 {total} 座。"

    if plan.intent == "group":
        if not rows:
            return f"没有找到符合条件的桥梁。"
        lines = [f"按区域统计结果如下（共 {len(rows)} 组）："]
        for label, total in rows:
            lines.append(f"  · {_text(label)}：{total} 座")
        return "\n".join(lines)

    if not rows:
        detail = plan.describe(include_intent=False)
        if detail:
            return f"没有找到“{detail}”的桥梁。可以换个说法，例如“有哪些有问题的桥梁”。"
        return "没有找到符合条件的桥梁。可以换个说法，例如“有哪些有问题的桥梁”。"

    header = f"共找到 {len(rows)} 座桥梁："

    if plan.intent == "detail":
        lines = [header]
        imp_fields = (
            ("管理人员", "imp_manager"), ("联系电话", "imp_phone"),
            ("村", "imp_village"), ("乡镇", "imp_town"), ("县市区", "imp_county"),
            ("地理位置", "imp_location"), ("建设年份", "imp_build_year"),
            ("整治方案", "imp_remedy_plan"), ("整治进度", "imp_remedy_progress"),
            ("整治预算", "imp_remedy_budget"), ("隐患程度", "imp_hidden_degree"),
            ("结构材料", "imp_material"), ("结构类型", "imp_structure"),
            ("交通系统桥梁", "imp_traffic"), ("是否废弃", "imp_abandoned"),
            ("问题描述", "imp_problem_desc"),
        )
        quick_fields = (
            ("隐患等级", "hiddenLevel"), ("处置方案", "remedyPlan"),
            ("处置进度", "remedyProgress"), ("建成年代", "buildYear"),
        )
        for i, row in enumerate(rows, 1):
            item = dict(zip(columns, row))
            shown: set[str] = set()

            def add(label: str, value: Any, limit: int = 160) -> None:
                if label in shown or value is None:
                    return
                text = str(value).strip()
                if not text:
                    return
                lines.append(f"   {label}：{text[:limit]}")
                shown.add(label)

            extra: dict[str, Any] = {}
            for key in ("fields", "ext", "associate_layers"):
                if key in item and item[key]:
                    try:
                        parsed = json.loads(item[key]) if isinstance(item[key], str) else item[key]
                    except (ValueError, TypeError):
                        parsed = {}
                    if isinstance(parsed, dict):
                        extra = parsed
                        break
            title = _text(
                extra.get(cfg.json_name_key)
                or item.get("bridge_name")
                or item.get("name")
                or item.get("title")
            )
            code = _text(item.get("code") or extra.get(cfg.json_code_key))
            lines.append(f"{i}. {title}（{code}）" if code != "-" else f"{i}. {title}")
            if item.get("address"):
                lines.append(f"   位置：{item['address']}")
            coordinate = _text(item.get("coordinate"))
            if coordinate != "-":
                m = re.search(r"POINT\s*Z?\s*\(\s*([-\d.]+)\s+([-\d.]+)", coordinate, re.I)
                if m:
                    lines.append(f"   经纬度：经度 {m.group(1)}，纬度 {m.group(2)}")
                else:
                    lines.append(f"   经纬度：{coordinate}")
            # important_target 是管护人/结构等属性的权威来源，优先展示
            for label, key in imp_fields:
                add(label, item.get(key))
            for label, key in quick_fields:
                add(label, extra.get(key))
            for label, key in (("管理人员", "managerName"), ("联系电话", "managerPhone")):
                add(label, extra.get(key))
            for label, key in (
                ("备注", "remark"), ("核查备注", "review_remarks"),
                ("采集时间", "capture_date"), ("创建时间", "created_at"),
            ):
                add(label, item.get(key), 120)
            lines.append("")
        return "\n".join(lines).rstrip()

    lines = [header]
    for i, row in enumerate(rows, 1):
        item = dict(zip(columns, row))
        parts = [f"{i}. {_text(item.get('name'))}"]
        code = _text(item.get("code"))
        if code != "-":
            parts[0] += f"（{code}）"
        region = _text(item.get("region"))
        city = _text(item.get("city"))
        if region != "-" and city != "-" and city not in region:
            parts.append(f"位置：{city}{region}")
        elif region != "-":
            parts.append(f"位置：{region}")
        elif city != "-":
            parts.append(f"位置：{city}")
        ts = _text(item.get("ts"))
        if ts != "-":
            parts.append(f"时间：{ts[:19]}")
        lines.append("   ".join(parts))
    if len(rows) >= plan.limit:
        lines.append(f"（最多显示 {plan.limit} 条，可用“前 100 条”等方式调整）")
    return "\n".join(lines)


def run_query(conn, plan: QueryPlan, cfg: Config, roles: Roles, dialect: str = "postgres") -> dict[str, Any]:
    special_replies = {
        "out_of_scope": (OUT_OF_SCOPE_REPLY, "范围外问题"),
        "explain": (CONCEPT_EXPLAIN_REPLY, "口径说明"),
        "need_bridge": (NEED_BRIDGE_REPLY, "需要指定桥梁"),
        "need_topic": (NEED_TOPIC_REPLY, "需要指定主题"),
    }
    if plan.intent in special_replies:
        answer, label = special_replies[plan.intent]
        return {
            "answer": answer,
            "sql": "",
            "params": [],
            "plan": label,
            "columns": [],
            "rows": [],
        }
    sql, params = build_query(plan, cfg, roles)
    columns, rows = execute(conn, sql, params, dialect=dialect)
    answer = format_answer(plan, columns, rows, cfg)
    return {
        "answer": answer,
        "sql": sql,
        "params": list(params),
        "plan": plan.describe(),
        "columns": columns,
        "rows": rows,
    }
