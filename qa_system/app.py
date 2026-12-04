"""命令行入口与会话管理。"""

from __future__ import annotations

import argparse
import sys
import time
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
from .llm import chat_reply, fallback
from .nlp import NEED_TOPIC_REPLY, parse, snapshot

# 规则和模型都没听懂时的反问，不再返回「没有找到符合条件的桥梁」
RETRY_UNSURE_REPLY = (
    "没太理解这个问题。请换个说法，例如"
    "「有问题的桥梁有多少个」「按乡镇统计异常桥梁」「鸭婆桥的坐标」。"
)

# 命中这些 label 说明问句已经锁定了具体实体，查不到就是真没有，
# 不需要再拿给模型重试
_LOCK_LABELS = ("桥梁名称", "桥梁编号", "区域=", "地区=", "城市=", "管理人员=", "村=")


def _locked_entity(plan) -> bool:
    if plan.manager:
        return True
    return any(any(key in f.label for key in _LOCK_LABELS) for f in plan.filters)


def _is_bare_list(plan) -> bool:
    """规则只给了一个没有任何约束的列表，等于没听懂。"""
    return (
        plan.intent == "list"
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and not plan.manager
        and not plan.group_by
    )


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
    # 多轮上下文：上一问的口径/实体快照，供「那醴陵市呢」「它呢」承接。
    # 网页端每个请求新建 Session，由 web.py 按 session_id 存取并传入。
    context: dict[str, Any] | None = None

    def resolve(self, question: str, context: dict[str, Any] | None = None) -> dict:
        """解析 + 执行，含大模型兜底、多轮承接与可见标记。

        命令行的 ask、网页的 /api/ask 都必须走这一条路径，
        否则「模型兜底」只在一处生效，另一处仍然是纯 SQL。
        context 不传时使用 Session 自己的记忆（命令行长会话）。
        """
        started = time.perf_counter()
        ctx = context if context is not None else self.context
        plan = parse(question, self.cfg, self.roles, self.index, context=ctx)
        result = run_query(self.conn, plan, self.cfg, self.roles, dialect=self.dialect)
        model_used = "由本地模型辅助理解" in "；".join(plan.notes)

        # 规则给出了空结果、又没锁定任何实体、也不是「已知为空」（如地名不存在）：
        # 说明它很可能没听懂，按最初的设计交给大模型再理解一次。
        # identity（身份自述）是特判文本、天然没有数据行，必须排除，
        # 否则会被误当成「没听懂」强行送进模型。
        if (
            not model_used
            and not result["rows"]
            and self.cfg.llm_enabled
            and plan.intent not in {"out_of_scope", "explain", "identity", "read_only", "need_bridge", "need_topic"}
            and not plan.empty_hint
            and not _locked_entity(plan)
        ):
            retry = fallback(question, plan, self.cfg, self.roles, self.index, force=True)
            plan.model_attempted = plan.model_attempted or retry.attempted
            plan.model_elapsed += retry.elapsed
            if retry.error:
                plan.model_error = retry.error
            if retry.used and retry.plan is not None:
                candidate = run_query(self.conn, retry.plan, self.cfg, self.roles, dialect=self.dialect)
                retry.plan.model_attempted = plan.model_attempted
                retry.plan.model_elapsed = plan.model_elapsed
                retry.plan.model_error = plan.model_error
                plan, model_used = retry.plan, True
                result = candidate if candidate["rows"] else {**result, "answer": RETRY_UNSURE_REPLY}

        # 与桥梁无关的普通问答：交给大模型自由回答（意图分类已由规则+模型完成），
        # 模型不可用时才退回拒答话术。桥梁统计数字永远不进大模型，由 SQL 计算。
        chat_used = False
        if plan.intent == "out_of_scope" and not model_used and self.cfg.llm_enabled:
            cr = chat_reply(question, self.cfg)
            if cr.attempted:
                plan.model_attempted = True
                plan.model_elapsed += float(cr.elapsed or 0.0)
                if cr.error:
                    plan.model_error = plan.model_error or cr.error
            if cr.used and cr.answer:
                result = {
                    **result,
                    "answer": cr.answer,
                    "sql": "",
                    "params": [],
                    "plan": "大模型自由问答",
                }
                chat_used = True

        if chat_used:
            route = "chat"
        elif model_used:
            route = "llm"
        elif plan.intent == "identity":
            route = "identity"
        elif plan.intent == "read_only":
            route = "read_only"
        elif plan.intent in {"need_bridge", "need_topic"} or result["answer"] == RETRY_UNSURE_REPLY:
            route = "clarify"
        elif plan.intent == "out_of_scope":
            route = "out_of_scope"
        else:
            route = "rules"

        parts: list[str] = []
        if model_used:
            detail = plan.describe(include_intent=False)
            parts.append(f"（大模型理解：{detail or '未能提取出条件'}）")
        elif route == "clarify" and plan.model_attempted:
            parts.append("（大模型已尝试，但未能确定统计条件）")
        parts.append(result["answer"])
        # 说清楚了却查不到，多半是这个口径的字段在本地库里为空，
        # 不解释的话用户只会觉得「系统坏了」
        if plan.problem and not result["rows"]:
            parts.append(
                "说明：「有问题/隐患」口径依赖隐患等级字段（hiddenLevel），"
                "本地库这一列是空的，所以恒为 0。"
            )

        # 更新会话记忆：只记真正的查询类意图（身份/口径说明/反问不清空记忆）
        new_ctx = snapshot(plan)
        if new_ctx is not None:
            self.context = new_ctx

        return {
            "answer": "\n".join(parts),
            "sql": result["sql"],
            "params": result["params"],
            "plan": result["plan"],
            "rows": result["rows"],
            "model_used": model_used,
            "model_attempted": plan.model_attempted,
            "model_elapsed": round(plan.model_elapsed, 3),
            "model_error": plan.model_error,
            "route": route,
            "elapsed": round(time.perf_counter() - started, 3),
            "notes": [n for n in plan.notes if n != "由本地模型辅助理解"],
            "context": new_ctx,
        }

    def ask(self, question: str, verbose: bool = False) -> str:
        data = self.resolve(question)
        parts: list[str] = [data["answer"]]
        if verbose:
            parts.append("")
            parts.append(f"理解：{data['plan']}")
            parts.append(f"SQL：  {data['sql']}")
            parts.append(f"参数： {data['params']}")
            if data["model_used"]:
                parse_label = "大模型兜底"
            elif data["route"] == "chat":
                parse_label = "大模型自由问答"
            elif data["route"] == "identity":
                parse_label = "身份自述"
            else:
                parse_label = "正则规则"
            parts.append(f"解析： {parse_label}")
        if data["notes"]:
            parts.append("提示：" + "；".join(data["notes"]))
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
        from . import semantics

        print(cfg.summary())
        print(f"语义层:   {semantics.describe()}")
        print(f"缓存目录: {cfg.cache_dir}")

        # 数据库连通性：直接给结论，省得去网页上点一下才发现连不上
        try:
            from .db import connect

            conn = connect(cfg)
            conn.close()
            print("数据库:   在线")
        except Exception as exc:
            print(f"数据库:   离线 —— {format_error(exc)[:70]}")

        if cfg.llm_enabled:
            from .llm import probe

            ok = probe(cfg)
            print(f"模型:     {'在线' if ok else '离线（自动降级为纯规则模式）'}")
        else:
            print("模型:     —（未启用）")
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
