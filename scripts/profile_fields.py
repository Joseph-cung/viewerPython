# -*- coding: utf-8 -*-
"""数据库字段全量画像：枚举两张表所有列与 fields JSON 全部 key 的值域分布。

用途：研究「究竟能被问到哪些问题」——状态类字段（损坏程度/修复方法/整治进度等）
的取值范围是提问空间的上界，必须先摸清。

输出：scripts/field_profile.json（中间产物，供生成表格文档）
跑法：python scripts/profile_fields.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qa_system.config import Config
from qa_system.db import connect

# 值域展开阈值：distinct 超过它只给 top N 样本（姓名/编号/坐标这类无枚举意义）
FULL_DUMP_MAX = 80
TOP_N = 15
# 明确无研究价值的列（纯技术列）
SKIP_COLS = {"id", "project_code", "center", "sort", "enable"}


def profile_scalar(cur, table: str, col: str) -> dict:
    cur.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT {col}), COUNT(*) - COUNT({col}) FROM {table}"
    )
    total, distinct, nulls = cur.fetchone()
    info = {"column": col, "total_rows": total, "distinct": distinct, "nulls": nulls, "values": None}
    if distinct <= FULL_DUMP_MAX:
        cur.execute(
            f"SELECT {col}::text, COUNT(*) FROM {table} WHERE {col} IS NOT NULL "
            f"GROUP BY 1 ORDER BY 2 DESC"
        )
        info["values"] = [{"value": v, "count": n} for v, n in cur.fetchall()]
    elif distinct <= 500:
        cur.execute(
            f"SELECT {col}::text, COUNT(*) FROM {table} WHERE {col} IS NOT NULL "
            f"GROUP BY 1 ORDER BY 2 DESC LIMIT {TOP_N}"
        )
        info["values"] = [{"value": v, "count": n} for v, n in cur.fetchall()]
        info["truncated"] = True
    else:
        cur.execute(f"SELECT MIN({col}::text), MAX({col}::text) FROM {table} WHERE {col} IS NOT NULL")
        lo, hi = cur.fetchone()
        info["range"] = [lo, hi]
    return info


def profile_json(cur, table: str) -> list[dict]:
    cur.execute(f"SELECT DISTINCT jsonb_object_keys(fields) FROM {table} WHERE fields IS NOT NULL")
    keys = sorted(r[0] for r in cur.fetchall())
    out = []
    for key in keys:
        # key 可能含特殊字符，统一走参数化取出再聚合：先取 (key, value) 全量到内存（表很小）
        cur.execute(f"SELECT fields -> %s FROM {table} WHERE fields IS NOT NULL", (key,))
        raw = [r[0] for r in cur.fetchall()]
        values = [v for v in raw if v is not None]
        str_values = [str(v) for v in values]
        counts: dict[str, int] = {}
        for v in str_values:
            counts[v] = counts.get(v, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])
        info = {
            "key": key,
            "total_rows": len(raw),
            "filled": len(values),
            "nulls": len(raw) - len(values),
            "distinct": len(counts),
        }
        if len(counts) <= FULL_DUMP_MAX:
            info["values"] = [{"value": v, "count": n} for v, n in ranked]
        elif len(counts) <= 500:
            info["values"] = [{"value": v, "count": n} for v, n in ranked[:TOP_N]]
            info["truncated"] = True
        else:
            info["range"] = [ranked[0][0] if ranked else None, None]
            info["values"] = [{"value": v, "count": n} for v, n in ranked[:TOP_N]]
            info["truncated"] = True
        out.append(info)
    return out


def main() -> None:
    cfg = Config.from_env()
    conn = connect(cfg)
    cur = conn.cursor()
    profile: dict[str, dict] = {}
    for table in (cfg.table, cfg.important_table):
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name=%s ORDER BY ordinal_position",
            (table.split(".")[-1],),
        )
        cols = cur.fetchall()
        tinfo = {"table": table, "columns": [], "fields_json": []}
        for col, dtype in cols:
            if col == "fields":
                continue
            if col in SKIP_COLS:
                tinfo["columns"].append({"column": col, "data_type": dtype, "skipped": True})
                continue
            info = profile_scalar(cur, table, col)
            info["data_type"] = dtype
            tinfo["columns"].append(info)
        tinfo["fields_json"] = profile_json(cur, table)
        profile[table] = tinfo
    conn.close()
    out = Path(__file__).resolve().parent / "field_profile.json"
    out.write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")
    # 摘要打印
    for table, tinfo in profile.items():
        print(f"=== {table}")
        for c in tinfo["columns"]:
            if c.get("skipped"):
                print(f"  {c['column']:<14} (跳过)")
                continue
            n_values = len(c.get("values") or [])
            tag = f"值域{n_values}项" if n_values else f"基数{c['distinct']}"
            print(f"  {c['column']:<14} {c['data_type']:<12} {tag} 空{c['nulls']}")
        print(f"  --- fields JSON 共 {len(tinfo['fields_json'])} 个 key")
        for k in tinfo["fields_json"]:
            v = len(k.get("values") or [])
            print(f"    {k['key']:<16} 填{k['filled']:<5} 空{k['nulls']:<5} "
                  f"{'值域' + str(v) + '项' if v else '基数' + str(k['distinct'])}")
    print(f"\n完整画像: {out}")


if __name__ == "__main__":
    main()
