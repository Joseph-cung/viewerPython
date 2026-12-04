"""语义层：业务概念 -> SQL 片段。

设计原则（与 llm.py 的分工要分清）：
- 本模块只回答「这个指标怎么算」，不回答「用户问的是什么」。
- 问句理解在 nlp.py，口径词表与 SQL 表达式在这里，两者解耦。
- 加一个分组维度只改 config/semantics.yaml，不需要动 Python。
- 配置按文件 mtime 热加载，改完保存即生效，不用重启服务。

安全：
- SQL 片段由开发者书写，不来自用户输入；仍做基本校验，拒绝分号与注释符。
- 表别名约定为 q，engine 生成的语句形如 FROM <table> q。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - 没有 pyyaml 时语义层自动停用
    yaml = None  # type: ignore[assignment]

from .db import Roles

_FORBIDDEN = re.compile(r"(;|--|/\*)")

# 语义层 SQL 是按 quick_reporting 的真实结构写的；结构与预期不符时自动停用
_EXPECTED_JSON_COLUMN = "fields"
_EXPECTED_REGION_COLUMN = "address"


@dataclass(frozen=True)
class Dimension:
    id: str
    label: str
    sql: str
    aliases: tuple[str, ...] = ()
    # 地理维度（区县/乡镇）不算本项目的强信号，需要配合「桥」或口径词才放行；
    # 桥梁专属维度（结构类型/整治进度…）本身就是领域词，可直接放行
    generic: bool = False


_cache: dict[str, Any] = {"key": None, "dims": {}}


def config_path() -> Path:
    import os

    raw = os.getenv("QA_SEMANTICS_CONFIG")
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parent.parent / "config" / "semantics.yaml"


def _load() -> dict[str, Dimension]:
    """读取并缓存维度定义；文件变化（mtime/size）后自动重载。"""
    path = config_path()
    if yaml is None or not path.is_file():
        return {}
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime, stat.st_size)
    if _cache["key"] == key:
        return _cache["dims"]

    dims: dict[str, Dimension] = {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return _cache["dims"]

    raw_items = data.get("dimensions") if isinstance(data, dict) else None
    for raw in raw_items or []:
        if not isinstance(raw, dict):
            continue
        dim_id = str(raw.get("id") or "").strip()
        sql = str(raw.get("sql") or "").strip()
        if not dim_id or not sql or _FORBIDDEN.search(sql):
            continue
        dims[dim_id] = Dimension(
            id=dim_id,
            label=str(raw.get("label") or dim_id),
            sql=sql,
            aliases=tuple(str(a).strip() for a in (raw.get("aliases") or []) if str(a).strip()),
            generic=bool(raw.get("generic", False)),
        )

    _cache["key"], _cache["dims"] = key, dims
    return dims


def available(roles: Roles) -> bool:
    """语义层是否适用于当前表结构。

    演示库用的是 bridge_name / ext / township 这套简化列名，
    与语义层写死的 fields / address 不匹配，此时返回 False 以回退旧逻辑。
    """
    if not _load():
        return False
    return (
        (roles.json_column or "") == _EXPECTED_JSON_COLUMN
        and (roles.region_column or "") == _EXPECTED_REGION_COLUMN
    )


def dimension(dim_id: str | None) -> Dimension | None:
    if not dim_id:
        return None
    return _load().get(dim_id)


def all_dimensions() -> dict[str, Dimension]:
    return dict(_load())


def detect(text: str) -> Dimension | None:
    """从问句里识别分组维度：取最先出现的位置，同位置取更长的别名。

    「按隐患等级统计」-> hidden_level
    「各乡镇的隐患等级分布」-> township（单维度，交叉统计用 detect_all）
    """
    found = detect_all(text)
    return found[0] if found else None


def detect_all(text: str) -> list[Dimension]:
    """找出问句里出现的所有维度，按出现位置排序（同位置取更长的别名）。

    「各乡镇的隐患等级分布」-> [township, hidden_level]，用于二维交叉统计。
    """
    if not text:
        return []
    hits: list[tuple[int, int, Dimension]] = []
    for dim in _load().values():
        best: tuple[int, int] | None = None
        for alias in dim.aliases:
            pos = text.find(alias)
            if pos < 0:
                continue
            rank = (pos, -len(alias))
            if best is None or rank < best:
                best = rank
        if best is not None:
            hits.append((best[0], best[1], dim))

    hits.sort(key=lambda item: (item[0], item[1]))
    result: list[Dimension] = []
    seen: set[str] = set()
    for _, _, dim in hits:
        if dim.id in seen:
            continue
        seen.add(dim.id)
        result.append(dim)
    return result


def describe() -> str:
    """供 python main.py config 展示当前可用的维度。"""
    dims = _load()
    if not dims:
        return "未加载（config/semantics.yaml 不存在或 pyyaml 未安装）"
    return "、".join(f"{d.label}({d.id})" for d in dims.values())
