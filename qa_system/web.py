"""轻量 Web 问答页面（仅使用 Python 标准库，无需 Flask）。"""

from __future__ import annotations

import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .app import format_error, open_db_session, open_demo_session
from .config import Config
from .db import problem_condition, review_condition
from .nlp import parse
from .engine import execute, run_query

PAGE_PATH = Path(__file__).parent / "frontend" / "index.html"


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

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send(200, b'{"ok":true}', "application/json; charset=utf-8")
        elif parsed.path == "/api/stats":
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
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            question = str(payload.get("question", "")).strip()
            source = payload.get("source", "demo")
            if not question:
                raise ValueError("问题不能为空")
            session = open_demo_session(self.cfg) if source == "demo" else open_db_session(self.cfg)
            try:
                plan = parse(question, session.cfg, session.roles, session.index)
                result = run_query(session.conn, plan, session.cfg, session.roles, dialect=session.dialect)
                data = {
                    "answer": result["answer"],
                    "sql": result["sql"],
                    "params": result["params"],
                    "plan": result["plan"],
                }
            finally:
                session.close()
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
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


def serve(cfg: Config, port: int = 8000, host: str = "0.0.0.0") -> None:
    Handler.cfg = cfg
    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
