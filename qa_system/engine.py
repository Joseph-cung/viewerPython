"""查询计划 -> 参数化 SQL -> 执行 -> 中文回答。"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from . import semantics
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
    IDENTITY_REPLY,
    NEED_BRIDGE_REPLY,
    NEED_TOPIC_REPLY,
    OUT_OF_SCOPE_REPLY,
    READ_ONLY_REPLY,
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
    """管护人筛选：管护联络人在 important_target.fields 的中文键里。

    主表已是 important_target 时（important_table 留空），直接读本表 fields；
    否则退回跨表子查询（主表为 quick_reporting 的旧部署）。
    """
    if not roles.json_column:
        return "", []
    jc = roles.json_column
    # 本表 fields 里就有管护联络人（主表=important_target 时走这条）
    direct = f"(q.{jc} ->> '{IMPORTANT_MANAGER_KEY}') = %s"
    if not cfg.important_table:
        return direct, [manager]

    code_expr = f"(q.{jc} ->> '{_json_code_key(cfg)}')"
    condition = (
        f"({code_expr} IN ("
        f"SELECT i.fields ->> '{IMPORTANT_CODE_KEY}' FROM {cfg.important_table} i "
        f"WHERE i.{cfg.project_column} = %s "
        f"AND i.fields ->> '{IMPORTANT_MANAGER_KEY}' = %s"
        f") OR (q.{jc} ->> '{IMPORTANT_MANAGER_KEY}') = %s)"
    )
    return condition, [cfg.project_code, manager, manager]


def _abandoned_condition(cfg: Config, roles: Roles, abandoned: bool) -> tuple[str, list[Any]]:
    """废弃/在用筛选：读「是否废弃」字段（主表=important_target 时即本表 fields）。

    未登记该字段一律按「在用」处理：
    废弃 = 是否废弃='是'；在用 = 该字段不是'是'（含空/NULL）。
    """
    if not roles.json_column:
        return "", []
    jc = roles.json_column
    if not cfg.important_table:
        # 主表已是 important_target，直接读本表 fields
        expr = f"NULLIF(q.{jc} ->> '是否废弃', '') = '是'"
        return (expr if abandoned else f"(NOT {expr})"), []

    code_expr = f"(q.{jc} ->> '{_json_code_key(cfg)}')"
    sub = (
        f"SELECT i.fields ->> '{IMPORTANT_CODE_KEY}' FROM {cfg.important_table} i "
        f"WHERE i.{cfg.project_column} = %s "
        f"AND i.fields ->> '是否废弃' = '是'"
    )
    condition = f"({code_expr} IN ({sub}))" if abandoned else f"({code_expr} NOT IN ({sub}))"
    return condition, [cfg.project_code]


def _base_conditions(plan: QueryPlan, cfg: Config, roles: Roles) -> tuple[list[str], list[Any]]:
    """实体与属性筛选（管理人员 / 桥名 / 区域 / 隐患等级 / 年份…），不含业务口径。"""
    where = [f"q.{cfg.project_column} = %s"]
    params: list[Any] = [cfg.project_code]

    if plan.manager:
        condition, extra = _manager_condition(cfg, roles, plan.manager)
        if condition:
            where.append(f"({condition})")
            params.extend(extra)

    if plan.abandoned is not None:
        condition, extra = _abandoned_condition(cfg, roles, plan.abandoned)
        if condition:
            where.append(f"({condition})")
            params.extend(extra)

    if plan.remedy_progress and roles.json_column:
        op = " IS DISTINCT FROM " if plan.remedy_progress_negated else " = "
        where.append(f"({roles.json_column} ->> 'remedyProgress'){op}%s")
        params.append(plan.remedy_progress)

    for item in plan.filters:
        where.append(f"({item.sql})")
        params.extend(item.params)
    return where, params


def _metric_conditions(plan: QueryPlan, cfg: Config, roles: Roles) -> tuple[list[str], list[Any]]:
    """口径条件（核查状态 / 异常 / 隐患）。

    与基础筛选拆开，是为了算占比时能把它当分子：
    分母 = 基础筛选，分子 = 基础筛选 + 口径。
    """
    where: list[str] = []
    params: list[Any] = []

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
    return where, params


def _group_expression(
    plan: QueryPlan,
    roles: Roles,
    dialect: str,
    dim_id: str | None = None,
) -> str:
    """分组表达式：优先语义层维度（config/semantics.yaml），否则回退到区域列。

    语义层的 SQL 片段按 quick_reporting 真实结构书写，演示库结构不同，
    因此只有 postgres 方言且表结构匹配时才启用。
    """
    target = dim_id or plan.group_by
    if dialect == "postgres" and semantics.available(roles):
        dim = semantics.dimension(target)
        if dim is not None:
            return f"COALESCE({dim.sql}, '未知')"
    source = roles.region_column or roles.city_column
    if not source:
        return "'未知'"
    return f"COALESCE({source}::text, '未知')"


def build_query(
    plan: QueryPlan,
    cfg: Config,
    roles: Roles,
    dialect: str = "postgres",
) -> tuple[str, list[Any]]:
    """生成 SQL 与参数。用户输入一律走参数绑定，不进入 SQL 文本。"""
    base_where, base_params = _base_conditions(plan, cfg, roles)
    metric_where, metric_params = _metric_conditions(plan, cfg, roles)
    where = base_where + metric_where
    params = base_params + metric_params
    where_sql = " AND ".join(where)
    base_sql = " AND ".join(base_where)
    table = cfg.table
    name = roles.name_expr
    code = roles.code_expr
    region = roles.region_column or "NULL"
    city = roles.city_column or "NULL"
    time = roles.time_column or "NULL"

    if plan.intent == "count":
        # 占比：分母 = 基础筛选，分子 = 基础筛选 + 口径条件，一次查出。
        # 注意 FILTER 子句出现在 SELECT 列表，参数顺序必须在 WHERE 之前。
        if plan.ratio and metric_where and dialect == "postgres":
            metric_sql = " AND ".join(f"({c})" for c in metric_where)
            sql = (
                f"SELECT COUNT(*) AS total, "
                f"COUNT(*) FILTER (WHERE {metric_sql}) AS part "
                f"FROM {table} q WHERE {base_sql}"
            )
            return sql, metric_params + base_params
        sql = f"SELECT COUNT(*) AS total FROM {table} q WHERE {where_sql}"
        return sql, params

    if plan.intent == "group":
        group_expr = _group_expression(plan, roles, dialect)
        order = "ASC" if plan.order_dir == "asc" else "DESC"
        # 组内数量阈值（「拥有超过10个桥梁的乡镇」）→ HAVING；参数跟在 WHERE 之后、LIMIT 之前
        having_sql = ""
        having_params: list[Any] = []
        if plan.having_gt is not None:
            having_sql = f" HAVING COUNT(*) > %s"
            having_params = [plan.having_gt]
        elif plan.having_gte is not None:
            having_sql = f" HAVING COUNT(*) >= %s"
            having_params = [plan.having_gte]
        # 交叉统计：两个维度同时分组
        if plan.group_by2 and dialect == "postgres" and semantics.dimension(plan.group_by2):
            expr2 = _group_expression(plan, roles, dialect, dim_id=plan.group_by2)
            sql = (
                f"SELECT {group_expr} AS label, {expr2} AS label2, COUNT(*) AS total "
                f"FROM {table} q WHERE {where_sql} "
                f"GROUP BY 1, 2{having_sql} ORDER BY 1, 3 DESC LIMIT %s"
            )
            return sql, params + having_params + [plan.limit]
        if plan.ratio and dialect == "postgres":
            sql = (
                f"SELECT {group_expr} AS label, COUNT(*) AS total, "
                f"ROUND(COUNT(*) * 100.0 / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct "
                f"FROM {table} q WHERE {where_sql} "
                f"GROUP BY 1{having_sql} ORDER BY total {order} LIMIT %s"
            )
        else:
            sql = (
                f"SELECT {group_expr} AS label, COUNT(*) AS total "
                f"FROM {table} q WHERE {where_sql} "
                f"GROUP BY 1{having_sql} ORDER BY total {order} LIMIT %s"
            )
        return sql, params + having_params + [plan.limit]

    order_sql = (
        f" ORDER BY q.{roles.time_column} DESC"
        if (plan.order_by == "time_desc" and roles.time_column) else ""
    )
    join_sql, join_params = _important_join(cfg, roles)

    if plan.intent == "phone_owner":
        # 手机号反查：联络电话在 fields 中文键里。主表=important_target 时
        # 直接读本表 fields（无需 join），旧主表才走 important_target 关联。
        if not roles.name_expr or not roles.json_column:
            plan.intent = "list"
        elif not cfg.important_table:
            jc = roles.json_column
            sql = (
                f"SELECT {roles.name_expr} AS bridge_name, {roles.code_expr} AS bridge_code, "
                f"q.{jc} ->> '管护联络人' AS manager, q.{jc} ->> '联络电话' AS phone "
                f"FROM {table} q WHERE {where_sql} "
                f"AND NULLIF(q.{jc} ->> '联络电话', '') = %s "
                f"ORDER BY bridge_name LIMIT %s"
            )
            return sql, params + [plan.phone or "", max(plan.limit, 100)]
        elif dialect != "postgres" or not join_sql:
            plan.intent = "list"
        else:
            sql = (
                f"SELECT {roles.name_expr} AS bridge_name, {roles.code_expr} AS bridge_code, "
                f"imp.imp_data ->> '管护联络人' AS manager, imp.imp_data ->> '联络电话' AS phone "
                f"FROM {table} q{join_sql} WHERE {where_sql} "
                f"AND (imp.imp_data ->> '联络电话') = %s "
                f"ORDER BY bridge_name LIMIT %s"
            )
            return sql, join_params + params + [plan.phone or "", max(plan.limit, 100)]

    if plan.intent == "manager_contact":
        # 联系人查询：管护联络人/电话在 fields 中文键里。主表=important_target
        # 时直接读本表 fields，旧主表才走 important_target 关联。
        if not roles.name_expr or not roles.json_column:
            plan.intent = "list"
        elif not cfg.important_table:
            jc = roles.json_column
            sql = (
                f"SELECT {roles.name_expr} AS bridge_name, {roles.code_expr} AS bridge_code, "
                f"q.{jc} ->> '管护联络人' AS manager, q.{jc} ->> '联络电话' AS phone "
                f"FROM {table} q WHERE {where_sql} "
                f"ORDER BY bridge_name LIMIT %s"
            )
            return sql, params + [max(plan.limit, 100)]
        elif dialect != "postgres" or not join_sql:
            plan.intent = "list"
        else:
            sql = (
                f"SELECT {roles.name_expr} AS bridge_name, {roles.code_expr} AS bridge_code, "
                f"imp.imp_data ->> '管护联络人' AS manager, imp.imp_data ->> '联络电话' AS phone "
                f"FROM {table} q{join_sql} WHERE {where_sql} "
                f"ORDER BY bridge_name LIMIT %s"
            )
            # 注意参数顺序：join 的 %s 出现在 WHERE 之前，必须排在最前
            return sql, join_params + params + [max(plan.limit, 100)]

    if plan.intent in {"detail", "navigation"}:
        # 单桥详情：返回整行，并把坐标转成可读文本；同时补充 important_target 属性。
        if roles.coordinate_column:
            if roles.coordinate_is_geometry:
                coord_expr = f"ST_AsText(q.{roles.coordinate_column})"
            else:
                coord_expr = f"q.{roles.coordinate_column}::text"
        else:
            coord_expr = "NULL"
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
            f"SELECT q.*, {coord_expr} AS coordinate{imp_select}, "
            f"COUNT(*) OVER() AS total_count "
            f"FROM {table} q{join_sql} WHERE {where_sql}{order_sql} LIMIT %s"
        )
        return sql, join_params + params + [plan.limit]

    sql = (
        f"SELECT {code} AS code, {name} AS name, {region} AS region, "
        f"{city} AS city, {time} AS ts, COUNT(*) OVER() AS total_count "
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
    except Exception:
        # 一条语句失败会让整个连接进入 aborted 状态，
        # 之后所有查询都报 "current transaction is aborted"。
        # 必须就地回滚，否则这个连接就废了。
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        try:
            cur.close()
        except Exception:
            pass
    return columns, rows


def _text(value: Any) -> str:
    if value is None:
        return "-"
    text = str(value).strip()
    return text or "-"


def format_answer(plan: QueryPlan, columns: list[str], rows: list[tuple], cfg: Config) -> str:
    if plan.intent == "count":
        row = rows[0] if rows else ()
        total = row[0] if row else 0
        detail = plan.describe(include_intent=False)
        if plan.empty_hint and total == 0:
            return plan.empty_hint
        if plan.ratio and len(row) >= 2:
            part = row[1] or 0
            pct = (part * 100.0 / total) if total else 0.0
            label = plan.metric_label()
            scope = f"（{detail}）" if detail and detail != "列出桥梁记录" else ""
            target = f"{part} 座{label}" if label else f"{part} 座"
            return f"共 {total} 座桥梁{scope}，其中 {target}，占 {pct:.2f}%。"
        return f"共 {total} 座。" if detail == "列出桥梁记录" else f"{detail}，共 {total} 座。"

    if plan.intent == "group":
        if not rows:
            return plan.empty_hint or "没有找到符合条件的桥梁。"
        title = plan.group_label or "区域"
        cross_note = ""

        # 交叉统计：label / label2 / total
        if plan.group_by2:
            title2 = plan.group_label2 or plan.group_by2
            if all(_text(row[1]) == "未知" for row in rows):
                # 第二维度整列为空，退化成单维度，避免刷出上百行「未知 N 座」
                cross_note = f"（「{title2}」在当前数据里为空，只按{title}统计）"
                rows = [(row[0], row[2]) for row in rows]
            else:
                grouped: dict[str, list[tuple[str, int]]] = {}
                for row in rows:
                    grouped.setdefault(_text(row[0]), []).append((_text(row[1]), row[2]))
                lines = [f"按{title} × {title2} 分布（共 {len(grouped)} 个{title}）："]
                shown = 0
                for key, items in grouped.items():
                    parts = "、".join(f"{label2} {n} 座" for label2, n in items)
                    lines.append(f"  · {key}：{parts}")
                    shown += 1
                    if shown >= 50:
                        lines.append(f"  …（还有 {len(grouped) - shown} 个{title}未显示）")
                        break
                return "\n".join(lines)

        # 整列都是「未知」说明该字段在数据里全为空，别让用户以为是筛错了
        if len(rows) == 1 and _text(rows[0][0]) == "未知":
            return (
                f"「{title}」这个字段在当前数据里全部为空，无法分组统计。\n"
                f"可能是该字段没有同步到本地库。可以换个维度试试，"
                f"例如「按隐患程度统计」「按结构类型统计」。"
            )

        lines = [f"按{title}统计结果如下（共 {len(rows)} 组）{cross_note}："]
        # 带筛选范围时写进标题（如「按乡镇统计（村=北斗村）」），避免答非所问的观感
        scope = plan.describe(include_intent=False)
        if plan.group_by:
            scope = scope.replace(f"按 {plan.group_label or plan.group_by} 分组", "")
            scope = scope.replace("；；", "；").strip("； ")
        has_scope = bool(plan.filters) or plan.manager or plan.having_gte is not None or plan.having_gt is not None
        if scope and scope != "列出桥梁记录" and has_scope:
            lines[0] = f"按{title}统计（{scope}）结果如下（共 {len(rows)} 组）{cross_note}："
        for row in rows[:30]:
            if plan.ratio and len(row) >= 3:
                lines.append(f"  · {_text(row[0])}：{row[1]} 座（占 {row[2]}%）")
            else:
                lines.append(f"  · {_text(row[0])}：{row[1]} 座")
        if len(rows) > 30:
            lines.append(f"  …（共 {len(rows)} 组，仅显示前 30 组）")
        return "\n".join(lines)

    if plan.intent == "phone_owner":
        if not rows:
            return f"库里没有以「{plan.phone}」为联系电话的管护联络人记录，请确认号码是否正确。"
        pairs: dict[str, set[str]] = {}
        bridges: list[str] = []
        for row in rows:
            person = _text(row[2]) if len(row) > 2 and _text(row[2]) != "-" else "未知"
            phone = _text(row[3]) if len(row) > 3 else "-"
            pairs.setdefault(person, set()).add(phone)
            bridges.append(_text(row[0]))
        lines = [f"「{plan.phone}」对应的管护联络人是 {person}" for person in pairs]
        for person, phones in pairs.items():
            for ph in sorted(phones):
                if ph != "-":
                    lines.append(f"联系电话：{ph}")
        note = "、".join(bridges[:10])
        if len(bridges) > 10:
            note += f" 等 {len(bridges)} 座"
        elif len(bridges) > 1:
            note += f"（共 {len(bridges)} 座）"
        lines.append(f"管护桥梁：{note}")
        return "\n".join(lines)

    if plan.intent == "manager_contact":
        if not rows:
            return plan.empty_hint or f"没有找到管护联络人「{plan.manager}」的记录，请确认姓名是否正确。"
        pairs: dict[str, set[str]] = {}
        bridges: list[str] = []
        for row in rows:
            person = _text(row[2]) if len(row) > 2 and _text(row[2]) != "-" else plan.manager
            phone = _text(row[3]) if len(row) > 3 else "-"
            pairs.setdefault(person, set()).add(phone)
            bridges.append(_text(row[0]))
        lines: list[str] = []
        for person, phones in pairs.items():
            for ph in sorted(phones):
                lines.append(f"「{person}」的联系电话是 {ph}")
        note = "、".join(bridges[:10])
        if len(bridges) > 10:
            note += f" 等 {len(bridges)} 座"
        elif len(bridges) > 1:
            note += f"（共 {len(bridges)} 座）"
        lines.append(f"管护桥梁：{note}")
        return "\n".join(lines)

    if not rows:
        # 已知必然为空的原因（如地名不存在）优先直接说明，别给通用兜底话术
        if plan.empty_hint:
            return plan.empty_hint
        detail = plan.describe(include_intent=False)
        if detail:
            return f"没有找到“{detail}”的桥梁。可以换个说法，例如“有哪些有问题的桥梁”。"
        return "没有找到符合条件的桥梁。可以换个说法，例如“有哪些有问题的桥梁”。"

    # 真实总数来自 SQL 的 COUNT(*) OVER() 窗口列；被 50 条上限截断时标题要明说，
    # 不能把「符合条件 314 座、显示前 50 座」写成「共找到 50 座」
    total = None
    if rows and columns:
        try:
            total = rows[0][columns.index("total_count")]
        except (ValueError, IndexError):
            total = None
    if total and len(rows) < total:
        header = f"共找到 {total} 座桥梁，显示前 {len(rows)} 座："
    else:
        header = f"共找到 {len(rows)} 座桥梁："
    # 列表标题带上问题的口径/条件，让用户一眼看出这批桥回答的是哪个问题
    # （「隐患程度=无，共找到 50 座桥梁」而不是光秃秃的「共找到 50 座桥梁」）
    if plan.intent == "list":
        scope = plan.describe(include_intent=False)
        if scope and scope != "列出桥梁记录":
            header = f"{scope}，{header}"

    if plan.intent == "navigation":
        item = dict(zip(columns, rows[0]))
        title = _text(item.get("bridge_name") or item.get("name") or item.get("title"))
        address = _text(item.get("address") or item.get("imp_location"))
        coord_text = _text(item.get("coordinate"))
        lines = [f"🧭 {title} 的导航信息："]
        if address != "-":
            lines.append(f"   位置：{address}")
        m = re.search(r"POINT\s*Z?\s*\(\s*([\-\d.]+)\s+([\-\d.]+)", coord_text, re.I)
        if m:
            lines.append(f"   坐标：经度 {m.group(1)}，纬度 {m.group(2)}")
            lines.append("")
            lines.append("点击下方按钮开始导航。")
        else:
            lines.append("   坐标：未登记，无法导航")
        return "\n".join(lines)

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
        extra = f"，符合条件共 {total} 座" if total and len(rows) < total else ""
        lines.append(f"（最多显示 {plan.limit} 条{extra}，可用“前 100 条”等方式调整）")
    return "\n".join(lines)


def run_query(conn, plan: QueryPlan, cfg: Config, roles: Roles, dialect: str = "postgres") -> dict[str, Any]:
    special_replies = {
        "out_of_scope": (OUT_OF_SCOPE_REPLY, "范围外问题"),
        "explain": (CONCEPT_EXPLAIN_REPLY, "口径说明"),
        "identity": (IDENTITY_REPLY, "身份与能力说明"),
        "read_only": (READ_ONLY_REPLY, "只读系统拒绝写操作"),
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
    sql, params = build_query(plan, cfg, roles, dialect=dialect)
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
