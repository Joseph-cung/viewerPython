"""数据画像卡：把库概况 + fields JSON 值域分布压缩成给 LLM 的素材。

用途：注入 llm.py 的意图识别 prompt，作为防幻觉锚点——
模型只能"在菜单里点菜"（字段与值都来自这里），不能自己造。

数据来源：scripts/profile_fields.py 的全库画像产物 field_profile.json；
按 mtime 热加载，重新跑画像脚本后即生效。文件缺失时返回空串，
prompt 退回 vocab.yaml 的值域白名单（仍然安全，只是少了数量分布）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_cache: dict[str, object] = {"key": None, "card": ""}

# 只挑对提问有价值的 fields 键进卡（长文本/编号类不进，控制 token）
_PROFILE_LABELS = {
    "hiddenDegree": "隐患程度",
    "material": "结构材料",
    "structureType": "结构类型",
    "remedyPlan": "处置方案",
    "remedyProgress": "整治进度",
    "buildYear": "建成年份",
    "abandoned": "是否废弃",
    "trafficSystem": "交通系统桥梁",
}

# important_target 是混装表（桥梁只占一小部分），只用于村/坐标/联系人关联
_MIXED_TABLE_NOTE = (
    "注意：important_target 是重点目标混装表（桥梁/河道/危险区/水闸等 80+ 类实体），"
    "桥梁统计一律以 quick_reporting 为准，不要拿 important_target 的行数当桥梁数。"
)


def _profile_path() -> Path:
    raw = os.getenv("QA_FIELD_PROFILE")
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parent.parent / "scripts" / "field_profile.json"


def card() -> str:
    """渲染画像卡文本；无画像文件时返回空串。"""
    path = _profile_path()
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return ""
    if _cache["key"] == key:
        return str(_cache["card"])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        _cache["key"], _cache["card"] = key, ""
        return ""

    lines: list[str] = []
    qr = data.get("public.quick_reporting") or {}
    fields_json = qr.get("fields_json") or []
    # abandoned 全表填写，用它的 filled 近似桥梁总数
    total = next((f.get("filled") for f in fields_json if f.get("key") == "abandoned"), None)
    if total:
        lines.append(f"【库概况】quick_reporting 桥梁核查主表共 {total} 座，扩展属性在 fields JSON 列。")
    for fj in fields_json:
        key_name = str(fj.get("key") or "")
        label = _PROFILE_LABELS.get(key_name)
        if not label:
            continue
        vals = fj.get("values") or []
        if not vals:
            filled = fj.get("filled") or 0
            hint = "当前全库无值" if not filled else f"{filled} 条有值"
            lines.append(f"- {label}（{key_name}）：{hint}")
            continue
        dist = "，".join(f"{v['value']}:{v['count']}" for v in vals[:8])
        distinct = fj.get("distinct") or len(vals)
        suffix = f"（共 {distinct} 个不同值）" if distinct > len(vals) else ""
        lines.append(f"- {label}（{key_name}）：{dist}{suffix}")
    if data.get("public.important_target"):
        lines.append(_MIXED_TABLE_NOTE)

    text = "\n".join(lines)
    _cache["key"], _cache["card"] = key, text
    return text
