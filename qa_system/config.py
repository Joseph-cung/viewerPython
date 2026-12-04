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

try:
    import yaml
except ImportError:  # pragma: no cover - 没有 pyyaml 时退回环境变量/内置默认值
    yaml = None  # type: ignore[assignment]

_IDENT = re.compile(r"^[A-Za-z_\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff]*$")
_QUALIFIED = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*$")
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

PROVIDERS = ("ollama", "openai", "none")


def _deep_merge(base: dict, override: dict) -> dict:
    """浅层覆盖 + 嵌套 dict 合并；override 优先。"""
    out = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _interpolate(value: Any) -> Any:
    """把 ${VAR} 替换成环境变量值，未定义时置空（避免把字面量当密钥发出去）。"""
    if isinstance(value, str):
        return _ENV_REF.sub(lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def llm_config_dir() -> Path:
    """大模型配置文件所在目录；可用 QA_LLM_CONFIG_DIR 指向部署目录。"""
    raw = os.getenv("QA_LLM_CONFIG_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parent.parent / "config"


def load_llm_profile() -> tuple[dict[str, Any], str]:
    """读取 config/llm.yaml 与 llm.local.yaml，返回 (生效 profile, 来源说明)。

    优先级：llm.local.yaml > llm.yaml > 内置默认值。
    文件缺失、pyyaml 未安装、格式错误都静默降级，不影响规则主路径。
    """
    base = llm_config_dir()
    merged: dict[str, Any] = {}
    sources: list[str] = []
    if yaml is not None:
        for name in ("llm.yaml", "llm.local.yaml"):
            path = base / name
            if not path.is_file():
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if isinstance(data, dict):
                merged = _deep_merge(merged, data)
                sources.append(name)
    merged = _interpolate(merged)

    profiles = merged.get("profiles")
    active = str(merged.get("active") or "")
    profile: dict[str, Any] = {}
    if isinstance(profiles, dict) and isinstance(profiles.get(active), dict):
        profile = profiles[active]
    profile = _deep_merge(merged.get("defaults") or {}, profile)

    where = f"{base.name}/{' + '.join(sources)}" if sources else "内置默认值"
    return profile, f"{active or '(未指定)'} · {where}"


def load_db_profile() -> tuple[dict[str, Any], str]:
    """读取 config/database.yaml 与 database.local.yaml，返回 (连接配置, 来源说明)。

    优先级：database.local.yaml > database.yaml > 内置默认值。
    环境变量 QA_HOST / QA_PORT / QA_DB / QA_USER / QA_PASSWORD 仍可覆盖。
    """
    base = llm_config_dir()
    merged: dict[str, Any] = {}
    sources: list[str] = []
    if yaml is not None:
        for name in ("database.yaml", "database.local.yaml"):
            path = base / name
            if not path.is_file():
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if isinstance(data, dict):
                merged = _deep_merge(merged, data)
                sources.append(name)
    merged = _interpolate(merged)

    connections = merged.get("connections")
    active = str(merged.get("active") or "")
    profile: dict[str, Any] = {}
    if isinstance(connections, dict) and isinstance(connections.get(active), dict):
        profile = connections[active]
    profile = _deep_merge(merged.get("schema") or {}, profile)

    where = f"{base.name}/{' + '.join(sources)}" if sources else "内置默认值"
    return profile, f"{active or '(未指定)'} · {where}"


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
    db_source: str = ""                 # 当前生效的连接配置与来源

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

    # 本地/内网大模型兜底：配置文件在 config/llm.yaml，改 active 即可切换服务商
    # 环境变量 QA_LLM_* 优先级最高，可临时覆盖不重启配置
    # 模型名称一律写在 config/llm.yaml 的 profile 里，代码不内置任何模型名
    llm_enabled: bool = True
    llm_provider: str = "ollama"        # ollama | openai | none
    llm_url: str = "http://127.0.0.1:11434"
    llm_model: str = ""                 # 空表示未配置，来自 config/llm.yaml 的 profile.model
    llm_api_key: str = ""
    llm_timeout: int = 20
    llm_temperature: float = 0.0
    llm_max_tokens: int = 300
    llm_extra_params: dict[str, Any] = field(default_factory=dict)  # 原样透传给请求体
    llm_source: str = ""                # 当前生效的 profile 与配置文件来源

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
        if self.llm_provider not in PROVIDERS:
            raise ValueError(f"不支持的 llm_provider: {self.llm_provider}（可选 {', '.join(PROVIDERS)}）")
        if self.llm_provider == "none":
            self.llm_enabled = False

    @property
    def llm_endpoint(self) -> str:
        """OpenAI 兼容服务的 chat/completions 地址，自动补全 /v1 与路径。"""
        base = (self.llm_url or "").strip().rstrip("/")
        if not base:
            return ""
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"

    @property
    def llm_models_url(self) -> str:
        """探测服务可用性的地址。"""
        base = (self.llm_url or "").strip().rstrip("/")
        if not base:
            return ""
        if self.llm_provider == "openai":
            if base.endswith("/v1"):
                return base + "/models"
            return base + "/v1/models"
        return base + "/api/tags"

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

        # 大模型参数：config/llm.yaml 给底，环境变量 QA_LLM_* 覆盖
        profile, llm_source = load_llm_profile()
        env_keys = [
            k for k in os.environ
            if k.startswith("QA_LLM_") and k != "QA_LLM_CONFIG_DIR"
        ]
        if env_keys:
            llm_source += f"（环境变量覆盖 {len(env_keys)} 项）"
        enabled_default = "1" if profile.get("enabled", True) else "0"

        # 数据库连接：config/database.yaml 给底，环境变量 QA_HOST 等覆盖
        db_profile, db_source = load_db_profile()

        kwargs: dict[str, Any] = {
            "host": env("HOST", str(db_profile.get("host", "127.0.0.1"))),
            "port": int(env("PORT", str(db_profile.get("port", 5432)))),
            "dbname": env("DB", str(db_profile.get("dbname", "viewer_server"))),
            "user": env("USER", str(db_profile.get("user", "postgres"))),
            "password": env("PASSWORD", str(db_profile.get("password", "airsat_pass"))),
            "connect_timeout": int(env("CONNECT_TIMEOUT", str(db_profile.get("connect_timeout", 5)))),
            "table": env("TABLE", str(db_profile.get("table", "public.quick_reporting"))),
            "important_table": env("IMPORTANT_TABLE", str(db_profile.get("important_table", "public.important_target"))),
            "project_code": env("PROJECT_CODE", str(db_profile.get("project_code", "NCQL"))),
            "project_column": env("PROJECT_COLUMN", str(db_profile.get("project_column", "project_code"))),
            "db_source": db_source,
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
            "llm_enabled": env("LLM_ENABLED", enabled_default).lower() not in {"0", "false", "no", "off"},
            "llm_provider": env("LLM_PROVIDER", str(profile.get("provider", "ollama"))).lower(),
            "llm_url": env("LLM_URL", str(profile.get("base_url", "http://127.0.0.1:11434"))),
            "llm_model": env("LLM_MODEL", str(profile.get("model", ""))),
            "llm_api_key": env("LLM_API_KEY", str(profile.get("api_key", ""))),
            "llm_timeout": int(env("LLM_TIMEOUT", str(profile.get("timeout", 20)))),
            "llm_temperature": float(env("LLM_TEMPERATURE", str(profile.get("temperature", 0)))),
            "llm_max_tokens": int(env("LLM_MAX_TOKENS", str(profile.get("max_tokens", 300)))),
            "llm_extra_params": dict(profile.get("extra_params") or {}),
            "llm_source": llm_source,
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

    def masked_key(self) -> str:
        key = (self.llm_api_key or "").strip()
        if not key:
            return "(未设置)"
        if len(key) <= 8:
            return "*" * len(key)
        return key[:4] + "*" * (len(key) - 8) + key[-4:]

    def summary(self) -> str:
        if not self.llm_enabled:
            llm = "关闭（纯规则模式）"
        else:
            llm = f"{self.llm_provider} · {self.llm_model} @ {self.llm_url}"
        return (
            f"地址:     {self.user}@{self.host}:{self.port}/{self.dbname}\n"
            f"表:       {self.table}\n"
            f"项目:     {self.project_column} = '{self.project_code}'\n"
            f"连接来源: {self.db_source or '内置默认值'}\n"
            f"大模型:   {llm}\n"
            f"配置来源: {self.llm_source or '内置默认值'}\n"
            f"密钥:     {self.masked_key()}"
        )
