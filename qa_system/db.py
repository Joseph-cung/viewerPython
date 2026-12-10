"""PostgreSQL 连接、表结构内省、列角色推断与 NCQL 训练索引。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import Config

try:  # 演示模式不需要 psycopg2
    import psycopg2
except ImportError:  # pragma: no cover
    psycopg2 = None  # type: ignore[assignment]


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    samples: list[Any] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)

    @property
    def is_numeric(self) -> bool:
        t = self.data_type.lower()
        return any(k in t for k in ("int", "numeric", "decimal", "real", "double", "float", "money"))

    @property
    def is_bool(self) -> bool:
        return "bool" in self.data_type.lower()

    @property
    def is_json(self) -> bool:
        return "json" in self.data_type.lower() or any(
            isinstance(s, (dict, list)) for s in self.samples
        )

    @property
    def is_text(self) -> bool:
        t = self.data_type.lower()
        return any(k in t for k in ("char", "text", "varchar", "citext"))


@dataclass
class Roles:
    name_column: str | None = None
    code_column: str | None = None
    problem_column: str | None = None
    problem_type: str = ""
    problem_expr: str | None = None
    review_column: str | None = None
    coordinate_column: str | None = None
    # 坐标列是 PostGIS geometry（要用 ST_AsText）还是普通文本（直接取值）
    coordinate_is_geometry: bool = False
    anomaly_expr: str | None = None
    region_column: str | None = None
    city_column: str | None = None
    time_column: str | None = None
    json_column: str | None = None
    # 隐患程度在 JSON 里的实际键名：派生库用 hiddenDegree，真实库(test/prod)只有中文「隐患程度」
    degree_key: str = "hiddenDegree"
    name_expr: str = "NULL"
    code_expr: str = "NULL"

    def describe(self) -> str:
        lines = [
            f"桥梁名称: {self.name_expr}",
            f"桥梁编号: {self.code_expr}",
            f"问题标记: {self.problem_expr or self.problem_column or '未识别'} ({self.problem_type or '-'})",
            f"隐患程度键: {self.degree_key}",
            f"核查字段: {self.review_column or '未识别'}",
            f"坐标字段: {self.coordinate_column or '未识别'}",
            f"异常标记: {self.anomaly_expr or '未识别'}",
            f"区域字段: {self.region_column or '未识别'}",
            f"城市字段: {self.city_column or '未识别'}",
            f"时间字段: {self.time_column or '未识别'}",
            f"JSON 字段: {self.json_column or '未识别'}",
        ]
        return "\n".join(lines)


def connect(cfg: Config):
    """建立 PostgreSQL 连接；未安装驱动时给出明确提示。

    本系统只做读查询，连接设为 autocommit：
    避免一条语句失败后整个连接进入 aborted 状态，让后续查询全部报
    "current transaction is aborted"。
    """
    if psycopg2 is None:
        raise RuntimeError(
            "缺少 psycopg2，请先执行: python -m pip install psycopg2-binary"
        )
    conn = psycopg2.connect(**cfg.dsn)
    conn.autocommit = True
    return conn


def _split_table(table: str) -> tuple[str, str]:
    if "." in table:
        schema, name = table.split(".", 1)
        return schema, name
    return "public", table


def introspect(conn, cfg: Config, sample_limit: int = 50) -> list[ColumnInfo]:
    """读取表字段定义 + 少量 NCQL 样例值，用于自动识别列角色。"""
    schema, name = _split_table(cfg.table)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position
            """,
            (schema, name),
        )
        definitions = cur.fetchall()
    if not definitions:
        raise RuntimeError(f"表 {cfg.table} 不存在或当前账号无权访问")

    columns = [ColumnInfo(str(n), str(t)) for n, t in definitions]
    index = {c.name: i for i, c in enumerate(columns)}

    # 尽量只取 NCQL 的样例；若 project_column 名字不对则降级为全表样例
    for predicate, params in (
        (f"WHERE {cfg.project_column} = %s", (cfg.project_code,)),
        ("", ()),
    ):
        try:
            limit_sql = f"SELECT * FROM {cfg.table} {predicate} LIMIT %s"
            with conn.cursor() as cur:
                cur.execute(limit_sql, params + (sample_limit,))
                sample_rows = cur.fetchall()
            break
        except Exception:
            sample_rows = []
    else:
        sample_rows = []

    for row in sample_rows:
        for col_name, pos in index.items():
            if pos >= len(row):
                continue
            value = row[pos]
            if value is None or value == "":
                continue
            samples = columns[pos].samples
            if len(samples) < 12 and value not in samples:
                samples.append(value)

    # JSON 键需要从全部 NCQL 记录中收集：隐患字段可能只出现在少量已核查记录里
    for col in columns:
        if not col.is_json:
            continue
        key_fn = "jsonb_object_keys" if "jsonb" in col.data_type.lower() else "json_object_keys"
        for predicate, params in (
            (f"WHERE {cfg.project_column} = %s", (cfg.project_code,)),
            ("", ()),
        ):
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT DISTINCT {key_fn}({col.name}) FROM {cfg.table} {predicate} LIMIT 100",
                        params,
                    )
                    col.keys = [str(r[0]) for r in cur.fetchall() if r[0]]
                break
            except Exception:
                continue
    return columns


def _score(name: str, hints: Iterable[str]) -> int:
    low = name.lower()
    score = 0
    for hint in hints:
        h = hint.lower()
        if low == h:
            score = max(score, 4)
        elif low.startswith(h) or low.endswith(h):
            score = max(score, 3)
        elif h in low:
            score = max(score, 2)
    return score


NAME_HINTS = ("name", "title", "bridge_name", "bridgename", "mc", "名称", "桥名", "标题", "桥梁名称")
CODE_HINTS = ("report_code", "bridge_code", "bridgecode", "code", "no", "number", "serial", "编号", "代码", "序号")
PROBLEM_HINTS = (
    "problem", "issue", "danger", "risk", "hidden", "defect", "fault", "status", "state",
    "result", "level", "flag", "check", "question", "问题", "隐患", "病害", "危险",
    "异常", "状态", "结果", "等级", "风险", "核查", "处置",
)
REGION_HINTS = ("town", "township", "street", "area", "region", "district", "county", "location", "address", "乡镇", "街道", "区域", "区县", "地址", "位置", "所在地")
CITY_HINTS = ("city", "city_name", "county", "district", "市", "县", "区")
TIME_HINTS = ("created_at", "updated_at", "create_time", "update_time", "time", "date", "created", "updated", "时间", "日期", "创建")
JSON_HINTS = ("json", "ext", "extra", "data", "detail", "extend", "附加", "扩展", "详情")
REVIEW_HINTS = ("review", "checked", "verified", "核查", "审核", "复核")
COORD_HINTS = ("center", "coordinate", "geom", "geometry", "经纬度", "坐标")
SKIP_FOR_NAME_CODE = {"id", "pk", "primary", "project_id", "projectid"}

# important_target 中的固定 JSON 键（来自真实数据结构，不是用户输入）
IMPORTANT_CODE_KEY = "桥梁编号"
IMPORTANT_MANAGER_KEY = "管护联络人"


def detect_roles(columns: Sequence[ColumnInfo], cfg: Config) -> Roles:
    """根据字段名、类型、样例值自动推断各列角色；配置显式指定时优先配置。"""
    roles = Roles()
    by_name = {c.name: c for c in columns}

    def ranked(hints: Iterable[str], available: Sequence[ColumnInfo], min_score: int = 2) -> list[ColumnInfo]:
        scored = [( _score(c.name, hints), c) for c in available if c.name not in SKIP_FOR_NAME_CODE]
        scored = [(s, c) for s, c in scored if s >= min_score]
        # 同分时优先有样例值的列（避免选中全空的 region 之类的字段）
        scored.sort(key=lambda item: (item[0], bool(item[1].samples)), reverse=True)
        return [c for _, c in scored]

    def pick(hints: Iterable[str], available: Sequence[ColumnInfo], min_score: int = 2) -> str | None:
        found = ranked(hints, available, min_score)
        return found[0].name if found else None

    name_col = cfg.name_column or pick(NAME_HINTS, columns)
    code_col = cfg.code_column or pick(CODE_HINTS, columns)
    problem_col = cfg.problem_column or pick(PROBLEM_HINTS, columns)
    review_col = cfg.review_column or pick(REVIEW_HINTS, columns)
    coord_col = cfg.coordinate_column or pick(COORD_HINTS, columns, min_score=2)
    region_col = cfg.region_column or pick(REGION_HINTS, columns)
    city_col = cfg.city_column or pick(CITY_HINTS, columns)
    time_col = cfg.time_column or pick(TIME_HINTS, columns)

    json_candidates = [c for c in columns if c.is_json]
    if not json_candidates:
        json_candidates = [c for c in columns if _score(c.name, JSON_HINTS) >= 3]

    def keys_of(info: ColumnInfo) -> set[str]:
        found = set(info.keys)
        for sample in info.samples:
            if isinstance(sample, (dict, list)):
                obj = sample[0] if isinstance(sample, list) and sample else sample
                if isinstance(obj, dict):
                    found.update(obj.keys())
            elif isinstance(sample, str):
                try:
                    obj = json.loads(sample)
                    if isinstance(obj, dict):
                        found.update(obj.keys())
                except (ValueError, TypeError):
                    pass
        return found

    if cfg.json_column:
        json_col = cfg.json_column
    elif json_candidates:
        wanted = {cfg.json_name_key, cfg.json_code_key, "hiddenLevel"}
        json_col = max(json_candidates, key=lambda c: len(keys_of(c) & wanted)).name
    else:
        json_col = None

    json_keys: set[str] = keys_of(by_name[json_col]) if json_col and json_col in by_name else set()

    def json_expr(key: str) -> str:
        if not json_col or (json_keys and key not in json_keys):
            return "NULL"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            return "NULL"
        return f"({json_col} ->> '{key}')"

    roles.name_column = name_col
    roles.code_column = code_col
    roles.review_column = review_col
    roles.coordinate_column = coord_col
    roles.region_column = region_col
    roles.city_column = city_col
    roles.time_column = time_col
    roles.json_column = json_col

    # 坐标列类型决定详情里用 ST_AsText 还是直接取值：
    # 真实库是 PostGIS geometry，派生库/演示库是文本
    if coord_col and coord_col in by_name:
        dtype = by_name[coord_col].data_type.lower()
        roles.coordinate_is_geometry = "geometry" in dtype or "geography" in dtype

    # 隐患程度实际键名：派生库(local)用 hiddenDegree，真实库(test/prod)只有中文「隐患程度」。
    # 供 nlp/llm 的「隐患程度=无」等筛选使用，避免筛选键在真实库恒为 NULL。
    if json_col and "隐患程度" in json_keys and "hiddenDegree" not in json_keys:
        roles.degree_key = "隐患程度"

    # NCQL 农桥核查：隐患等级在 JSON 的 hiddenLevel 里，普通列 status/level 全为常量或空
    if json_col and "insarImage" in json_keys and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", json_col):
        roles.anomaly_expr = f"({json_col} ? 'insarImage')"
    elif json_col and "隐患程度" in json_keys and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", json_col):
        # 真实库(test/prod)无 insarImage 派生键，但中文「隐患程度」完好：
        # 「异常」回退为 隐患程度≠无（与「有问题」同口径，1637/314），避免异常恒为 0。
        roles.anomaly_expr = f"({json_col} ->> '隐患程度') NOT IN ('无', '')"

    if not cfg.problem_column and json_col and "hiddenLevel" in json_keys:
        level_expr = f"CAST(NULLIF({json_col} ->> 'hiddenLevel', '') AS INTEGER)"
        roles.problem_expr = f"COALESCE({level_expr} >= {cfg.problem_min_level}, FALSE)"
        roles.problem_type = "expr"
    elif not cfg.problem_column and json_col and "hiddenDegree" in json_keys:
        # 派生库没有 hiddenLevel，隐患只体现在 hiddenDegree（无/轻微缺损/中等缺损/严重缺损）。
        # 「有/无问题」按 hiddenDegree 是否为「无」判定；此前 fallback 到全空的 status 列，
        # 导致「没有隐患的桥梁」等于不过滤（返回全部），与「隐患程度=无」答案不一致。
        deg_expr = f"COALESCE({json_col} ->> 'hiddenDegree', '')"
        roles.problem_expr = f"{deg_expr} NOT IN ('无', '')"
        roles.problem_type = "expr"
    elif not cfg.problem_column and json_col and "隐患程度" in json_keys:
        # 真实库(test/prod)连 hiddenDegree 都没有，只有中文「隐患程度」：
        # 「有/无问题」同样按是否为「无」判定，避免口径恒为 0。
        deg_expr = f"COALESCE({json_col} ->> '隐患程度', '')"
        roles.problem_expr = f"{deg_expr} NOT IN ('无', '')"
        roles.problem_type = "expr"
    else:
        roles.problem_column = problem_col
        if problem_col and problem_col in by_name:
            p = by_name[problem_col]
            roles.problem_type = "bool" if p.is_bool else "numeric" if p.is_numeric else "text"

    json_name = json_expr(cfg.json_name_key)
    if name_col and json_name != "NULL":
        # title 形如「花桥村花桥 农桥核查」，优先取 JSON 中的标准桥名
        if name_col == "title":
            roles.name_expr = f"COALESCE({json_name}, split_part({name_col}::text, ' ', 1))"
        else:
            roles.name_expr = f"COALESCE({name_col}::text, {json_name})"
    else:
        roles.name_expr = f"{name_col}::text" if name_col else json_name

    json_code = json_expr(cfg.json_code_key)
    roles.code_expr = f"COALESCE({code_col}::text, {json_code})" if code_col else json_code
    return roles


def problem_condition(roles: Roles, cfg: Config, positive: bool = True) -> tuple[str, tuple[Any, ...]]:
    """生成“有问题 / 没问题”的 SQL 条件片段。"""
    if roles.problem_expr:
        return (f"({roles.problem_expr})", ()) if positive else (f"(NOT {roles.problem_expr})", ())

    col = roles.problem_column
    if not col:
        return "", ()
    mode = cfg.problem_mode
    if mode == "auto":
        mode = "true" if roles.problem_type == "bool" else (
            "nonzero" if roles.problem_type == "numeric" else "values"
        )
    if mode == "true":
        return (f"{col} IS TRUE", ()) if positive else (f"({col} IS FALSE OR {col} IS NULL)", ())
    if mode == "nonzero":
        return (f"{col} <> 0", ()) if positive else (f"({col} = 0 OR {col} IS NULL)", ())
    if mode == "nonempty":
        empty = f"NULLIF(BTRIM(CAST({col} AS TEXT)), '')"
        return (f"{empty} IS NOT NULL", ()) if positive else (f"{empty} IS NULL", ())
    values = tuple(cfg.problem_true_values) or ("1",)
    placeholders = ",".join(["%s"] * len(values))
    expr = f"CAST({col} AS TEXT)"
    if positive:
        return f"{expr} IN ({placeholders})", values
    return f"({expr} NOT IN ({placeholders}) OR {expr} IS NULL)", values


def review_condition(roles: Roles, cfg: Config, reviewed: bool = True) -> tuple[str, tuple[Any, ...]]:
    """生成“已核查 / 未核查”的 SQL 条件片段。

    NCQL 的核查状态在 fields->>'review'（三套环境字段格式一致），不依赖独立列；
    非 NCQL / 旧表仍用 roles.review_column。
    """
    values = tuple(cfg.review_done_values) or ("1", "2")
    placeholders = ",".join(["%s"] * len(values))
    col = roles.review_column
    if col:
        expr = f"CAST({col} AS TEXT)"
    elif roles.json_column:
        # 主表 fields 里的 review 键
        expr = f"NULLIF({roles.json_column} ->> 'review', '')"
    else:
        return "", ()
    if reviewed:
        return f"({expr} IN ({placeholders}))", values
    return f"({expr} IS NULL OR {expr} NOT IN ({placeholders}))", values


def fetch_rows(conn, cfg: Config, limit: int = 20000) -> tuple[list[str], list[tuple]]:
    """读取 NCQL 全量数据（限定行数），用于训练索引。"""
    with conn.cursor() as cur:
        cur.execute(f"SELECT * FROM {cfg.table} WHERE {cfg.project_column} = %s LIMIT %s", (cfg.project_code, limit))
        names = [d[0] for d in cur.description]
        return names, cur.fetchall()


def fetch_important_managers(conn, cfg: Config, limit: int = 10000) -> list[str]:
    """读取 NCQL 全部管护联络人，用于训练索引。

    主表已是 important_target（important_table 留空）时直接从 cfg.table 读；
    否则从 important_table 跨表读。
    """
    src = cfg.important_table or cfg.table
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT DISTINCT fields ->> '{IMPORTANT_MANAGER_KEY}' "
            f"FROM {src} "
            f"WHERE {cfg.project_column} = %s AND fields ->> '{IMPORTANT_MANAGER_KEY}' IS NOT NULL "
            f"ORDER BY 1 LIMIT %s",
            (cfg.project_code, limit),
        )
        return [str(r[0]) for r in cur.fetchall() if r[0]]


def build_index(
    rows: Sequence[tuple],
    columns: Sequence[ColumnInfo],
    roles: Roles,
    cfg: Config,
) -> dict[str, Any]:
    """从 NCQL 数据构建本地检索索引（桥梁名/编号/区域/城市）。"""
    positions = {c.name: i for i, c in enumerate(columns)}

    def values_of(col: str | None, limit: int = 5000) -> list[str]:
        if not col or col not in positions:
            return []
        pos = positions[col]
        found: list[str] = []
        seen: set[str] = set()
        for row in rows:
            if pos >= len(row) or row[pos] is None:
                continue
            text = str(row[pos]).strip()
            if text and text not in seen:
                seen.add(text)
                found.append(text)
                if len(found) >= limit:
                    break
        return found

    cities = values_of(roles.city_column)
    if not cities and roles.region_column:
        # NCQL 没有独立城市列，从 address 中提取「醴陵市 / 攸县 / 炎陵县」等前缀
        for address in values_of(roles.region_column):
            m = re.match(r"^(.*?(?:市|县|区))", address)
            if m and m.group(1) not in cities:
                cities.append(m.group(1))

    # 编号前缀 → 区县映射：NCQL 的编号如 NCQL-QR-SFQNQ2，前两位 SF 代表石峰区。
    # 部分记录 address 被错填到别的区县（如 SF 前缀有 3 条填成雨花区/荷塘区），
    # 因此用多数投票从「代码前缀 + 地址前缀」统计出每个前缀对应的真实区县。
    city_prefixes: dict[str, str] = {}
    if roles.code_column and roles.region_column and roles.code_column in positions and roles.region_column in positions:
        code_pos = positions[roles.code_column]
        region_pos = positions[roles.region_column]
        votes: dict[str, dict[str, int]] = {}
        for row in rows:
            if code_pos >= len(row) or region_pos >= len(row):
                continue
            raw_code = row[code_pos]
            raw_region = row[region_pos]
            if raw_code is None or raw_region is None:
                continue
            parts = str(raw_code).split("-")
            if len(parts) < 3 or len(parts[2]) < 2:
                continue
            prefix = parts[2][:2].upper()
            m = re.match(r"^(.*?(?:市|县|区))", str(raw_region).strip())
            if not m:
                continue
            district = m.group(1)
            votes.setdefault(prefix, {})
            votes[prefix][district] = votes[prefix].get(district, 0) + 1
        for prefix, counts in votes.items():
            city_prefixes[prefix] = max(counts.items(), key=lambda kv: kv[1])[0]

    names = values_of(roles.name_column)
    managers: list[str] = []
    remedy_plans: list[str] = []
    if roles.json_column and roles.json_column in positions:
        pos = positions[roles.json_column]
        for row in rows:
            if pos >= len(row) or row[pos] is None:
                continue
            try:
                obj = json.loads(row[pos]) if isinstance(row[pos], str) else row[pos]
            except (ValueError, TypeError):
                continue
            if not isinstance(obj, dict):
                continue
            for key in (cfg.json_name_key, cfg.json_code_key):
                value = obj.get(key)
                if value and str(value) not in names and len(names) < 5000:
                    names.append(str(value))
            manager = obj.get("managerName")
            if manager and str(manager) not in managers and len(managers) < 5000:
                managers.append(str(manager))
            # 处置方案的真实取值，用于约束模型输出，避免它编出「马上修」这类值
            remedy = obj.get("remedyPlan")
            if remedy and str(remedy) not in remedy_plans and len(remedy_plans) < 50:
                remedy_plans.append(str(remedy))

    index = {
        "project_code": cfg.project_code,
        "table": cfg.table,
        "row_count": len(rows),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "names": names,
        "managers": managers,
        "remedy_plans": remedy_plans,
        "codes": values_of(roles.code_column),
        "regions": values_of(roles.region_column),
        "cities": cities,
        "city_prefixes": city_prefixes,
        "roles": {
            "name_column": roles.name_column,
            "code_column": roles.code_column,
            "problem_column": roles.problem_column,
            "problem_expr": roles.problem_expr,
            "review_column": roles.review_column,
            "coordinate_column": roles.coordinate_column,
            "anomaly_expr": roles.anomaly_expr,
            "problem_type": roles.problem_type,
            "region_column": roles.region_column,
            "city_column": roles.city_column,
            "time_column": roles.time_column,
            "json_column": roles.json_column,
            "name_expr": roles.name_expr,
            "code_expr": roles.code_expr,
        },
        "columns": [{"name": c.name, "data_type": c.data_type} for c in columns],
    }
    return index


def save_index(index: dict[str, Any], cfg: Config) -> Path:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.cache_dir / f"qa_index_{cfg.project_code.lower()}.json"
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_index(cfg: Config) -> dict[str, Any] | None:
    path = cfg.cache_dir / f"qa_index_{cfg.project_code.lower()}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if data.get("project_code") != cfg.project_code or data.get("table") != cfg.table:
        return None
    return data
