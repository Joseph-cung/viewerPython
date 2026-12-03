"""命令行入口与会话管理。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any

from .config import Config
from .db import (
    ColumnInfo,
    Roles,
    build_index,
    connect,
    detect_roles,
    fetch_important_managers,
    fetch_rows,
    introspect,
    load_index,
    save_index,
)
from .demo import create_demo_session
from .engine import run_query
from .nlp import parse

def format_error(exc: Exception) -> str:
    if isinstance(exc, UnicodeDecodeError) and exc.object:
        return exc.object.decode("gbk", errors="replace").strip()
    return str(exc).strip()


@dataclass
class Session:
    conn: Any
    cfg: Config
    columns: list[ColumnInfo]
    roles: Roles
    index: dict[str, Any]
    dialect: str

    def ask(self, question: str, verbose: bool = False) -> str:
        plan = parse(question, self.cfg, self.roles, self.index)
        result = run_query(self.conn, plan, self.cfg, self.roles, dialect=self.dialect)
        parts = [result["answer"]]
        if verbose:
            parts.append("")
            parts.append(f"理解：{result['plan']}")
            parts.append(f"SQL：  {result['sql']}")
            parts.append(f"参数： {result['params']}")
        if plan.notes:
            parts.append("提示：" + "；".join(plan.notes))
        return "\n".join(parts)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def open_db_session(cfg: Config) -> Session:
    conn = connect(cfg)
    try:
        columns = introspect(conn, cfg)
        roles = detect_roles(columns, cfg)
        index = load_index(cfg) or build_index([], columns, roles, cfg)
        return Session(conn, cfg, columns, roles, index, "postgres")
    except Exception:
        conn.close()
        raise


def open_demo_session(cfg: Config) -> Session:
    conn, demo_cfg, columns, roles, index, dialect = create_demo_session(cfg)
    return Session(conn, demo_cfg, columns, roles, index, dialect)


def train(session: Session) -> str:
    if session.dialect != "postgres":
        return "演示模式已内置训练索引，无需重新训练。"
    column_names, rows = fetch_rows(session.conn, session.cfg)
    columns = [ColumnInfo(name, "") for name in column_names]
    index = build_index(rows, columns, session.roles, session.cfg)
    managers = index.setdefault("managers", [])
    for manager in fetch_important_managers(session.conn, session.cfg):
        if manager not in managers:
            managers.append(manager)
    path = save_index(index, session.cfg)
    session.index = index
    return (
        f"训练完成：读取 project_code='{session.cfg.project_code}' 的 {len(rows)} 条记录，\n"
        f"收录桥梁名称 {len(index['names'])} 个、编号 {len(index['codes'])} 个、区域 {len(index['regions'])} 个、管护人 {len(managers)} 个。\n"
        f"索引文件：{path}"
    )


HELP = """可用命令：
  help            显示本帮助
  schema          查看识别到的字段角色
  train           从数据库重新读取 NCQL 数据并训练索引
  demo            切换到离线演示数据
  db              切换回数据库模式
  sql             显示/隐藏 SQL 细节
  quit / exit     退出

直接输入中文问题即可，例如：查出来有问题的桥梁有哪些"""


def interactive(session: Session, demo_session: Session | None, verbose: bool) -> None:
    print("NCQL 桥梁问答系统。输入 help 查看用法。")
    current = session
    source = "db"
    while True:
        try:
            question = input(f"[{source}] 问> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        cmd = question.lower()
        if cmd in {"quit", "exit", "q"}:
            break
        if cmd == "help":
            print(HELP)
            continue
        if cmd == "sql":
            verbose = not verbose
            print(f"SQL 细节：{'开' if verbose else '关'}")
            continue
        if cmd == "schema":
            print(current.roles.describe())
            continue
        if cmd == "train":
            print(train(current))
            continue
        if cmd == "demo":
            if demo_session is None:
                demo_session = open_demo_session(session.cfg)
            current, source = demo_session, "demo"
            print("已切换到离线演示数据（3 条样例）。")
            continue
        if cmd == "db":
            current, source = session, "db"
            print("已切换到数据库模式。")
            continue
        try:
            print(current.ask(question, verbose=verbose))
        except Exception as exc:
            print("查询失败：" + format_error(exc))
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NCQL 桥梁问答系统")
    parser.add_argument("command", nargs="?", default="chat", help="chat/ask/demo/schema/train/serve/config")
    parser.add_argument("question", nargs="*", help="要询问的中文问题")
    parser.add_argument("--port", type=int, default=8000, help="Web 服务端口（serve 命令）")
    parser.add_argument("--host", default="0.0.0.0", help="Web 服务绑定地址（默认 0.0.0.0，允许局域网访问）")
    parser.add_argument("-v", "--verbose", action="store_true", help="显示解析结果与 SQL")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.from_env()
    command = args.command.lower()
    question = " ".join(args.question)

    if command == "config":
        print(cfg.summary())
        print(f"缓存目录: {cfg.cache_dir}")
        if cfg.llm_enabled:
            from .llm import probe

            ok = probe(cfg)
            print(f"连通性:   {'在线' if ok else '离线（自动降级为纯规则模式）'}")
        else:
            print("连通性:   —（模型未启用）")
        return 0

    if command == "serve":
        from .web import local_ips, serve

        urls = [f"http://127.0.0.1:{args.port}"]
        urls += [f"http://{ip}:{args.port}" for ip in local_ips()]
        print("网页问答服务已启动，可通过以下地址访问（Ctrl+C 停止）：")
        for url in urls:
            print(f"  {url}")
        serve(cfg, port=args.port, host=args.host)
        return 0

    if command == "demo":
        session = open_demo_session(cfg)
        if question:
            print(session.ask(question, verbose=args.verbose))
            session.close()
            return 0
        interactive(session, None, args.verbose)
        session.close()
        return 0

    try:
        session = open_db_session(cfg)
    except Exception as exc:
        print("无法连接数据库：" + format_error(exc), file=sys.stderr)
        print("可先运行演示模式：python main.py demo \"查出来有问题的桥梁有哪些\"", file=sys.stderr)
        print("连接配置可用环境变量 QA_HOST / QA_PORT / QA_DB / QA_USER / QA_PASSWORD 覆盖。", file=sys.stderr)
        return 2

    try:
        if command == "schema":
            print(session.roles.describe())
            return 0
        if command == "train":
            print(train(session))
            return 0
        if question:
            print(session.ask(question, verbose=args.verbose))
            return 0
        interactive(session, None, args.verbose)
        return 0
    finally:
        session.close()
