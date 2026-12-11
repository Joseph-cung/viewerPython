"""轻量 Web 问答页面（仅使用 Python 标准库，无需 Flask）。"""

from __future__ import annotations

import base64
import hmac
import json
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .app import format_error, open_db_session, open_demo_session
from .config import Config
from .db import problem_condition, review_condition
from .engine import execute
from .llm import IDENTITY_SYSTEM_PROMPT, chat_stream
from .memory import Conversation
from .nlp import _IDENTITY_RE

PAGE_PATH = Path(__file__).parent / "frontend" / "index.html"

# 内置页面 Basic Auth：用户名固定 qa，密码复用 QA_API_TOKEN（不新增密钥，少记一份）。
# 浏览器对同源请求会自动带上已认证的 Basic 凭据，页面 JS 无需任何改动。
_BASIC_USER = "qa"
_BASIC_REALM = "NCQL QA"

# ---------------------------------------------------------------------------
# 多轮对话记忆：网页每个请求各自开数据库连接，但上下文要跨请求保留。
# 按 session_id（前端每次打开页面生成一个）存对话历史，
# 30 分钟无活动自动清理，避免内存无限增长。
# ---------------------------------------------------------------------------
# tuple 第 3 位是 last_list：最近一次列表的桥名顺序（「导航到第N座」承接用）
# tuple 第 4 位是 history：完整对话历史（Agent 意图理解的输入之一）
_CONTEXTS: dict[str, tuple[float, dict[str, Any], list[str] | None, list[dict[str, Any]]]] = {}
_CONTEXT_TTL = 1800.0
_CONTEXT_MAX = 200


def _get_context(session_id: str) -> dict[str, Any] | None:
    item = _CONTEXTS.get(session_id)
    if item is None:
        return None
    ts, ctx, last_list, history = item
    if time.time() - ts > _CONTEXT_TTL:
        _CONTEXTS.pop(session_id, None)
        return None
    return ctx


def _get_history(session_id: str) -> Conversation:
    """取会话的对话历史；过期或不存在返回空历史。"""
    item = _CONTEXTS.get(session_id)
    if item is None:
        return Conversation()
    if time.time() - item[0] > _CONTEXT_TTL:
        _CONTEXTS.pop(session_id, None)
        return Conversation()
    return Conversation.from_list(item[3])


def _get_last_list(session_id: str) -> list[str] | None:
    item = _CONTEXTS.get(session_id)
    if item is None:
        return None
    if time.time() - item[0] > _CONTEXT_TTL:
        return None
    return item[2]


def _set_context(
    session_id: str,
    ctx: dict[str, Any] | None,
    last_list: list[str] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> None:
    prev = _CONTEXTS.get(session_id)
    if last_list is None and prev:
        last_list = prev[2]  # 本问没有新列表时保留上一问的列表顺序
    if history is None and prev:
        history = prev[3]
    if not ctx and last_list is None and not history:
        _CONTEXTS.pop(session_id, None)
        return
    if len(_CONTEXTS) >= _CONTEXT_MAX:
        # 挤掉最早过期的会话
        oldest = min(_CONTEXTS, key=lambda k: _CONTEXTS[k][0])
        _CONTEXTS.pop(oldest, None)
    _CONTEXTS[session_id] = (time.time(), ctx, last_list, history or [])


def collect_stats(cfg: Config, source: str) -> dict[str, Any]:
    """侧边栏数据概览：总记录数 / 问题桥梁数 / 乡镇数 / 区县数。"""
    session = open_demo_session(cfg) if source == "demo" else open_db_session(cfg)
    try:
        table = session.cfg.table
        base = f"{session.cfg.project_column} = %s"
        base_params = [session.cfg.project_code]
        total = execute(session.conn, f"SELECT COUNT(*) FROM {table} WHERE {base}", base_params, session.dialect)[1][0][0]

        condition, extra = problem_condition(session.roles, session.cfg, positive=True)
        if condition:
            sql = f"SELECT COUNT(*) FROM {table} WHERE {base} AND ({condition})"
            problem = execute(session.conn, sql, base_params + list(extra), session.dialect)[1][0][0]
        else:
            problem = 0

        if session.roles.anomaly_expr:
            sql = f"SELECT COUNT(*) FROM {table} WHERE {base} AND ({session.roles.anomaly_expr})"
            anomaly = execute(session.conn, sql, base_params, session.dialect)[1][0][0]
        else:
            anomaly = 0

        review_cond, review_extra = review_condition(session.roles, session.cfg, reviewed=False)
        if review_cond:
            sql = f"SELECT COUNT(*) FROM {table} WHERE {base} AND {review_cond}"
            unreviewed = execute(session.conn, sql, base_params + list(review_extra), session.dialect)[1][0][0]
        else:
            unreviewed = 0

        regions = 0
        if session.roles.region_column:
            col = session.roles.region_column
            sql = f"SELECT COUNT(DISTINCT {col}) FROM {table} WHERE {base}"
            regions = execute(session.conn, sql, base_params, session.dialect)[1][0][0]

        return {
            "total": total,
            "problem": problem,
            "anomaly": anomaly,
            "normal": total - anomaly,
            "unreviewed": unreviewed,
            "reviewed": total - unreviewed,
            "regions": regions,
            "cities": len(session.index.get("cities", [])),
        }
    finally:
        session.close()


class Handler(BaseHTTPRequestHandler):
    cfg: Config

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _cors_headers(self) -> None:
        """跨域响应头：前端 NCQL 面板用完整 URL 直连本服务时需要。

        未配置 QA_ALLOWED_ORIGINS 时兼容旧行为（回显请求 Origin）；
        配置白名单后只回显在名单内的 Origin，其余不回显，浏览器会拦截跨域读取。
        """
        origin = self.headers.get("Origin") or ""
        allowed = self.cfg.allowed_origins
        if allowed:
            norm = origin.rstrip("/")
            if norm in allowed:
                self.send_header("Access-Control-Allow-Origin", origin)
        else:
            self.send_header("Access-Control-Allow-Origin", origin or "*")
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-KEY")
        self.send_header("Access-Control-Max-Age", "86400")

    def _basic_ok(self) -> bool:
        """内置页面 Basic Auth：用户名 qa、密码复用 QA_API_TOKEN。

        未配置 token 时不启用（向后兼容）。用户名/密码都用常量时间比对。
        """
        token = (self.cfg.api_token or "").strip()
        if not token:
            return True  # 未启用鉴权，页面直接放行
        header = self.headers.get("Authorization", "")
        if not header.lower().startswith("basic "):
            return False
        try:
            raw = base64.b64decode(header.split(None, 1)[1]).decode("utf-8")
            user, sep, pwd = raw.partition(":")
        except (ValueError, UnicodeDecodeError, IndexError):
            return False
        if not sep:
            return False
        return hmac.compare_digest(user, _BASIC_USER) and hmac.compare_digest(pwd, token)

    def _auth_ok(self) -> bool:
        """统一鉴权：Basic（内置页面）或 X-API-KEY + Origin（viewer-web）任一通过即可。

        - 未配置 QA_API_TOKEN：放行（向后兼容）；若配了 Origin 白名单仍校验。
        - 配了 token：Basic 用户名 qa/密码 token 通过，或 X-API-KEY == token 通过。
        - Origin 白名单只约束 X-API-KEY 这条跨域链路；Basic 是浏览器同源，不查 Origin。
        """
        token = (self.cfg.api_token or "").strip()
        allowed = self.cfg.allowed_origins

        if not token:
            if allowed:
                origin = (self.headers.get("Origin") or "").rstrip("/")
                if origin not in allowed:
                    return False
            return True

        # 方式一：内置页面 Basic（浏览器同源自动带凭据）
        basic_ok = self.headers.get("Authorization", "").lower().startswith("basic ") and self._basic_ok()
        # 方式二：viewer-web 跨域 X-API-KEY
        apikey_ok = hmac.compare_digest(self.headers.get("X-API-KEY", ""), token)

        if basic_ok:
            return True
        if not apikey_ok:
            return False
        if allowed:
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin not in allowed:
                return False
        return True

    def _unauthorized(self) -> None:
        # 页面请求带 WWW-Authenticate，浏览器才会弹出 Basic 登录框；
        # API 请求返回纯 JSON 401，避免前端 fetch 触发原生弹窗。
        self.send_response(401)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b'{"error":"unauthorized"}')))
        self.send_header("WWW-Authenticate", f'Basic realm="{_BASIC_REALM}", charset="UTF-8"')
        self._cors_headers()
        self.end_headers()
        self.wfile.write(b'{"error":"unauthorized"}')

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            # 客户端轮询时中途断开是正常现象，不吞掉会刷堆栈、误导排障。
            pass

    def do_OPTIONS(self) -> None:
        """浏览器 CORS 预检：POST + application/json 会先发 OPTIONS，必须放行。

        配了 Origin 白名单时，预检阶段就拒绝名单外来源；token 不在预检校验
        （浏览器预检按规范不带自定义头），真实 POST 时再校验 X-API-KEY。
        """
        allowed = self.cfg.allowed_origins
        if allowed:
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin not in allowed:
                self._send(403, b'{"error":"origin not allowed"}', "application/json; charset=utf-8")
                return
        try:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self._cors_headers()
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_stream(self, gen) -> None:
        """流式响应：模型逐段生成，逐段推给前端（能力自述等自由文本）。

        注意不能用 Transfer-Encoding: chunked——标准库 http.server 默认
        HTTP/1.0，浏览器不会解 chunked 帧，长度头会漏进正文（前科）。
        HTTP/1.0 的流式语义：不带 Content-Length，写到连接关闭为止。
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for piece in gen:
                if not piece:
                    continue
                self.wfile.write(piece.encode("utf-8"))
                self.wfile.flush()
        except Exception:  # noqa: BLE001 - 中途断流以已发内容为准
            pass
        finally:
            self.close_connection = True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send(200, b'{"ok":true}', "application/json; charset=utf-8")
            return
        # /api/stats 与主页面都走鉴权；health 保持公开供探活。
        if not self._auth_ok():
            self._unauthorized()
            return
        if parsed.path == "/api/stats":
            source = parse_qs(parsed.query).get("source", ["db"])[0]
            try:
                data = collect_stats(self.cfg, source)
            except Exception as exc:
                data = {"error": format_error(exc)}
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        elif parsed.path == "/api/page":
            self._send(200, PAGE_PATH.read_text(encoding="utf-8").encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(200, PAGE_PATH.read_text(encoding="utf-8").encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/ask":
            self._send(404, b'{"error":"not found"}', "application/json; charset=utf-8")
            return
        if not self._auth_ok():
            self._unauthorized()
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            question = str(payload.get("question", "")).strip()
            source = payload.get("source", "db")
            if not question:
                raise ValueError("问题不能为空")
            # 能力自述类问题（你是谁/你能做什么）：走大模型流式生成，不预设
            # 固定答案。模型不可用时静默落回常规路径（固定话术降级）。
            if _IDENTITY_RE.search(question):
                gen = chat_stream(question, self.cfg, IDENTITY_SYSTEM_PROMPT)
                if gen is not None:
                    self._send_stream(gen)
                    return
            session = open_demo_session(self.cfg) if source == "demo" else open_db_session(self.cfg)
            try:
                # 必须走 Session.resolve：它包含大模型兜底、多轮承接与「（大模型理解：…）」标记。
                # 之前这里直接调 parse + run_query，导致网页端完全绕过了兜底逻辑。
                session_id = str(payload.get("session_id") or "default")
                session.last_list = _get_last_list(session_id)
                data = session.resolve(
                    question,
                    context=_get_context(session_id),
                    history=_get_history(session_id),
                )
                _set_context(
                    session_id,
                    data.get("context"),
                    data.get("last_list"),
                    data.get("history"),
                )
                payload_out = {
                    "answer": data["answer"],
                    "navigation": data.get("navigation"),
                    "suggestions": data.get("suggestions") or [],
                    "sql": data["sql"],
                    "params": data["params"],
                    "plan": data["plan"],
                    "model_used": data["model_used"],
                    "model_attempted": data["model_attempted"],
                    "model_elapsed": data["model_elapsed"],
                    "route": data["route"],
                    "elapsed": data["elapsed"],
                    # 解析提示（如「未能识别条件X，已按全部桥梁统计」）：网页端必须可见，
                    # 否则用户看到全库数字却不知道系统没听懂
                    "notes": data.get("notes") or [],
                }
            finally:
                session.close()
            self._send(200, json.dumps(payload_out, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:
            data = {"error": format_error(exc)}
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def local_ips() -> list[str]:
    """返回本机可用于局域网访问的 IPv4 地址（去重、排除回环）。"""
    found: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip != "127.0.0.1" and ip not in found:
                found.append(ip)
    except OSError:
        pass
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        ip = probe.getsockname()[0]
        probe.close()
        if ip != "127.0.0.1" and ip not in found:
            found.append(ip)
    except OSError:
        pass
    return found


def serve(cfg: Config, port: int = 8771, host: str = "0.0.0.0") -> None:
    Handler.cfg = cfg
    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
