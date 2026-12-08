"""字段字典加载器：数据库字段 × 同义词 × 值域白名单。

设计原则：
- 字典内容在 config/vocab.yaml，加同义词/改值域只改配置，不动 Python。
- 供 llm.py 兜底注入 prompt（模型"查字典填空"）与 _to_plan 白名单校验共用。
- 按 mtime/size 热加载（与 semantics 同一模式），改完保存即生效。

安全边界：
- 值域白名单来自库内真实数据（开发者维护），模型输出必须命中标准值
  或经同义词反查映射到标准值，映射不上的一律丢弃——模型只选不造。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - 没有 pyyaml 时字段字典自动停用
    yaml = None  # type: ignore[assignment]


@dataclass(frozen=True)
class VocabField:
    key: str
    label: str
    type: str                       # bool | enum
    values: dict[str, tuple[str, ...]] = field(default_factory=dict)  # enum: 标准值->同义词
    synonyms_true: tuple[str, ...] = ()     # bool: 映射到 true 的同义词
    synonyms_false: tuple[str, ...] = ()    # bool: 映射到 false 的同义词
    column: str = ""                # quick_reporting.fields 的 JSON key
    note: str = ""


_cache: dict[str, Any] = {"key": None, "fields": {}, "by_key": {}}


def config_path() -> Path:
    raw = os.getenv("QA_VOCAB_CONFIG")
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parent.parent / "config" / "vocab.yaml"


def _load() -> dict[str, VocabField]:
    path = config_path()
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        key = None
    if _cache["key"] == key:
        return _cache["by_key"]
    fields: dict[str, VocabField] = {}
    if yaml is not None and key is not None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for item in data.get("fields") or []:
                if not isinstance(item, dict) or not item.get("key"):
                    continue
                f = VocabField(
                    key=str(item["key"]),
                    label=str(item.get("label") or item["key"]),
                    type=str(item.get("type") or "enum"),
                    values={
                        str(v): tuple(str(s) for s in syns or [])
                        for v, syns in (item.get("values") or {}).items()
                    },
                    synonyms_true=tuple(str(s) for s in item.get("synonyms_true") or []),
                    synonyms_false=tuple(str(s) for s in item.get("synonyms_false") or []),
                    column=str(item.get("column") or ""),
                    note=str(item.get("note") or ""),
                )
                fields[f.key] = f
        except Exception:
            fields = {}  # 配置损坏时宁可停用字典，也不给模型喂错信息
    _cache["key"], _cache["by_key"] = key, fields
    return fields


def get(key: str) -> VocabField | None:
    return _load().get(key)


def all_fields() -> dict[str, VocabField]:
    return dict(_load())


def normalize(value: Any, key: str) -> str | None:
    """把模型输出的值归一到标准值：精确命中标准值直接通过；
    命中同义词反查映射；都映射不上返回 None（调用方丢弃该条件）。"""
    f = get(key)
    if f is None or value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if f.type == "enum":
        if text in f.values:
            return text
        for std, syns in f.values.items():
            if text in syns:
                return std
        return None
    if f.type == "bool":
        low = text.lower()
        if low in {"true", "是", "1", "yes"}:
            return "true"
        if low in {"false", "否", "0", "no"}:
            return "false"
        if text in f.synonyms_true:
            return "true"
        if text in f.synonyms_false:
            return "false"
        return None
    return None


def prompt_text() -> str:
    """渲染成注入 LLM prompt 的字段说明文本。"""
    lines = []
    for f in _load().values():
        if f.type == "enum":
            allowed = "、".join(f"「{v}」" for v in f.values)
            syns = "、".join(sorted({s for group in f.values.values() for s in group}))
            lines.append(f"- {f.label}（输出键 {f.key}）：只能填 {allowed}；口语如 {syns}")
        else:
            yes = "、".join(f.synonyms_true[:8])
            no = "、".join(f.synonyms_false[:8])
            lines.append(f"- {f.label}（输出键 {f.key}）：true = {yes}；false = {no}")
        if f.note:
            lines.append(f"  说明：{f.note}")
    return "\n".join(lines)
