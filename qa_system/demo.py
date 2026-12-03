"""离线演示：使用用户提供的 3 条 NCQL 样例数据，无需数据库连接即可体验问答。"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from typing import Any

from .config import Config
from .db import ColumnInfo, Roles, build_index, detect_roles

# 用户提供的原始样例（project_code = NCQL）
SAMPLE_ROWS: list[dict[str, Any]] = [
    {
        "id": "1502015961460377600",
        "report_code": "NCQL-QR-LLSNQ307",
        "title": "花桥村花桥 农桥核查",
        "bridge_name": "花桥村花桥",
        "bridge_code": "LLSNQ307",
        "geom": "POINT Z(113.349897 27.690484 0) | 4326",
        "township": "醴陵市新阳乡",
        "city": "醴陵市",
        "problem_flag": 1,
        "review": 2,
        "ext": json.dumps({"bridgeCode": "LLSNQ307", "bridgeName": "花桥村花桥", "statusPhotos": "704424625496393728"}, ensure_ascii=False),
        "created_at": "2026-11-24 17:55:11.854817",
    },
    {
        "id": "1502015933740222464",
        "report_code": "NCQL-QR-LLSNQ157",
        "title": "桐子坡拱桥 农桥核查",
        "bridge_name": "桐子坡拱桥",
        "bridge_code": "LLSNQ157",
        "geom": "POINT Z(113.611105 27.814602 0) | 4326",
        "township": "醴陵市浦口镇",
        "city": "醴陵市",
        "problem_flag": 1,
        "review": 1,
        "ext": json.dumps({"bridgeCode": "LLSNQ157", "bridgeName": "桐子坡拱桥", "statusPhotos": "704424567610804224,704424567732439040,704424568135092224"}, ensure_ascii=False),
        "created_at": "2026-11-24 17:55:11.854817",
    },
    {
        "id": "1502016429968328704",
        "report_code": "NCQL-QR-SFQNQ2",
        "title": "九塘组桥 农桥核查",
        "bridge_name": "九塘组桥",
        "bridge_code": "SFQNQ2",
        "geom": "POINT Z(113.069733 27.939464 0) | 4326",
        "township": "石峰区清水塘街道",
        "city": "石峰区",
        "problem_flag": 1,
        "review": 2,
        "ext": json.dumps({"bridgeCode": "SFQNQ2", "bridgeName": "九塘组桥", "statusPhotos": "704423469416187904,704423469529434112"}, ensure_ascii=False),
        "created_at": "2026-11-24 17:55:11.854817",
    },
]

DEMO_COLUMN_DEFS = [
    ("id", "text"),
    ("report_code", "text"),
    ("title", "text"),
    ("project_code", "text"),
    ("bridge_name", "text"),
    ("bridge_code", "text"),
    ("geom", "text"),
    ("township", "text"),
    ("city", "text"),
    ("problem_flag", "integer"),
    ("review", "integer"),
    ("ext", "text"),
    ("created_at", "timestamp"),
]
COLUMNS = [ColumnInfo(n, t) for n, t in DEMO_COLUMN_DEFS]


def create_demo_session(base_cfg: Config) -> tuple[sqlite3.Connection, Config, list[ColumnInfo], Roles, dict[str, Any], str]:
    """返回 (连接, 演示配置, 列信息, 角色, 索引, 方言)。"""
    cfg = replace(
        base_cfg,
        table=base_cfg.table.split(".")[-1],
        important_table="",
        name_column="bridge_name",
        code_column="report_code",
        problem_column="problem_flag",
        review_column="review",
        coordinate_column="geom",
        region_column="township",
        city_column="city",
        time_column="created_at",
        json_column="ext",
        problem_mode="nonzero",
    )

    conn = sqlite3.connect(":memory:")
    conn.row_factory = None
    table = cfg.table.split(".")[-1]  # SQLite 不支持 schema.table 写法
    defs = ", ".join(f"{n} {t}" for n, t in DEMO_COLUMN_DEFS)
    conn.execute(f"CREATE TABLE {table} ({defs})")  # 表名已经过白名单校验
    for row in SAMPLE_ROWS:
        values = [row.get(name, "NCQL" if name == "project_code" else None) for name, _ in DEMO_COLUMN_DEFS]
        placeholders = ",".join(["?"] * len(values))
        conn.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)
    conn.commit()

    roles = detect_roles(COLUMNS, cfg)
    rows = [tuple(r.get(name, "NCQL" if name == "project_code" else None) for name, _ in DEMO_COLUMN_DEFS) for r in SAMPLE_ROWS]
    index = build_index(rows, COLUMNS, roles, cfg)
    return conn, cfg, COLUMNS, roles, index, "sqlite"
