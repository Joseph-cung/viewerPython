"""运行配置：环境变量 / 命令行参数 -> Config。

环境变量统一使用 QA_ 前缀，例如：
    QA_HOST=127.0.0.1
    QA_PORT=5432
    QA_DB=postgres
    QA_USER=postgres
    QA_PASSWORD=airsat_pass
    QA_TABLE=public.quick_reporting
    QA_IMPORTANT_TABLE=public.important_target
    QA_PROJECT_CODE=NCQL
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_IDENT = re.compile(r"^[A-Za-z_\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff]*$")
_QUALIFIED = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*$")


def _safe_identifier(value: str, label: str) -> str:
    """列名/表名白名单校验：只允许字母数字下划线（及中文列名），拒绝任意表达式。"""
    if not _QUALIFIED.match(value or ""):
        raise ValueError(f"{label} 不是合法的表名/列名: {value!r}")
    return value


def _safe_column(value: str, label: str) -> str:
    if not _IDENT.match(value or ""):
        raise ValueError(f"{label} 不是合法的列名: {value!r}")
    return value


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = "viewer_server"
    user: str = "postgres"
    password: str = "airsat_pass"
    connect_timeout: int = 5

    table: str = "public.quick_reporting"
    # 补充信息表：NCQL 的管护人、电话、村、结构等字段在这里最完整。
    # 按 fields->>'bridgeCode' = important_target.fields->>'桥梁编号' 一对一关联。
    important_table: str = "public.important_target"
    project_code: str = "NCQL"
    project_column: str = "project_code"

    # 以下留空时由 schema.py 自动从表结构/样例值推断
    name_column: str | None = None
    code_column: str | None = None
    problem_column: str | None = None
    review_column: str | None = None
    coordinate_column: str | None = None
    region_column: str | None = None
    city_column: str | None = None
    time_column: str | None = None
    json_column: str | None = None

    # JSON 字段内取桥梁名称/编号的键名
    json_name_key: str = "bridgeName"
    json_code_key: str = "bridgeCode"

    # “有问题”的判定方式：nonzero / true / nonempty / values / expr
    problem_mode: str = "auto"
    # NCQL fields.hiddenLevel >= 该值视为“有问题”
    problem_min_level: int = 1
    problem_true_values: tuple[str, ...] = ("1", "2", "true", "t", "yes", "y", "是", "有", "存在问题")
    # NCQL review 字段中代表“已核查”的取值；其余（含 0/NULL）视为未核查
    review_done_values: tuple[str, ...] = ("1", "2")

    # 本地大模型兜底（Ollama）：规则无法确定时启用；可用 QA_LLM_ENABLED=0 关闭
    llm_enabled: bool = True
    llm_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:3b"
    llm_timeout: int = 20

    cache_dir: Path = field(default_factory=lambda: Path.home() / ".qa_cache")

    def __post_init__(self) -> None:
        self.table = _safe_identifier(self.table, "table")
        if self.important_table:
            self.important_table = _safe_identifier(self.important_table, "important_table")
        for attr in (
            "project_column", "name_column", "code_column", "problem_column",
            "review_column", "coordinate_column", "region_column", "city_column", "time_column", "json_column",
        ):
            value = getattr(self, attr)
            if value:
                setattr(self, attr, _safe_column(value, attr))
        if self.problem_mode not in {"auto", "nonzero", "true", "nonempty", "values"}:
            raise ValueError(f"不支持的 problem_mode: {self.problem_mode}")

    @property
    def dsn(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
            "connect_timeout": self.connect_timeout,
            "client_encoding": "UTF8",
        }

    @classmethod
    def from_env(cls, **overrides: Any) -> "Config":
        def env(name: str, default: str) -> str:
            value = os.getenv("QA_" + name)
            return default if value is None or value == "" else value

        kwargs: dict[str, Any] = {
            "host": env("HOST", "127.0.0.1"),
            "port": int(env("PORT", "5432")),
            "dbname": env("DB", "viewer_server"),
            "user": env("USER", "postgres"),
            "password": env("PASSWORD", "airsat_pass"),
            "connect_timeout": int(env("CONNECT_TIMEOUT", "5")),
            "table": env("TABLE", "public.quick_reporting"),
            "important_table": env("IMPORTANT_TABLE", "public.important_target"),
            "project_code": env("PROJECT_CODE", "NCQL"),
            "project_column": env("PROJECT_COLUMN", "project_code"),
            "name_column": os.getenv("QA_NAME_COLUMN") or None,
            "code_column": os.getenv("QA_CODE_COLUMN") or None,
            "problem_column": os.getenv("QA_PROBLEM_COLUMN") or None,
            "review_column": os.getenv("QA_REVIEW_COLUMN") or None,
            "coordinate_column": os.getenv("QA_COORDINATE_COLUMN") or None,
            "region_column": os.getenv("QA_REGION_COLUMN") or None,
            "city_column": os.getenv("QA_CITY_COLUMN") or None,
            "time_column": os.getenv("QA_TIME_COLUMN") or None,
            "json_column": os.getenv("QA_JSON_COLUMN") or None,
            "json_name_key": env("JSON_NAME_KEY", "bridgeName"),
            "json_code_key": env("JSON_CODE_KEY", "bridgeCode"),
            "problem_mode": env("PROBLEM_MODE", "auto").lower(),
            "problem_min_level": int(env("PROBLEM_MIN_LEVEL", "1")),
            "cache_dir": Path(env("CACHE_DIR", str(Path.home() / ".qa_cache"))),
            "llm_enabled": env("LLM_ENABLED", "1").lower() not in {"0", "false", "no", "off"},
            "llm_url": env("LLM_URL", "http://127.0.0.1:11434"),
            "llm_model": env("LLM_MODEL", "qwen2.5:3b"),
            "llm_timeout": int(env("LLM_TIMEOUT", "20")),
        }
        raw_values = os.getenv("QA_PROBLEM_TRUE_VALUES")
        if raw_values:
            kwargs["problem_true_values"] = tuple(
                v.strip() for v in raw_values.split(",") if v.strip()
            )
        raw_review = os.getenv("QA_REVIEW_DONE_VALUES")
        if raw_review:
            kwargs["review_done_values"] = tuple(
                v.strip() for v in raw_review.split(",") if v.strip()
            )
        if str(kwargs.get("important_table", "")).strip().lower() in {"0", "false", "no", "off", "none"}:
            kwargs["important_table"] = ""
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)

    def summary(self) -> str:
        return (
            f"数据库: {self.user}@{self.host}:{self.port}/{self.dbname}\n"
            f"表:     {self.table}\n"
            f"项目:   {self.project_column} = '{self.project_code}'"
        )
