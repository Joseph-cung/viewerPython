"""验证「三条解析路径」是否真的在工作。

用法：
    python scripts/verify_llm.py
    python scripts/verify_llm.py --url http://127.0.0.1:8771

不加 --url 时直接测 Session.resolve；加 --url 时走浏览器相同的 /api/ask。
会检查配置与模型连通性，然后跑 7 条问句，逐条告诉你：
走的是正则、大模型、反问还是拒答，耗时多少，有没有可见标记。

判定以接口返回的 route / model_used 为准，不靠耗时猜测。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from qa_system.app import format_error, open_db_session
from qa_system.config import Config
from qa_system.llm import _service_available

# (预期路径, 问句)
CASES = [
    ("正则直出", "异常的桥梁有多少个"),
    ("正则直出", "按结构类型统计"),
    ("模型兜底", "哪些桥该拆了"),
    ("模型兜底", "桥梁状况不太好的有哪些"),
    ("反问", "桥梁的总体情况"),
    ("反问", "哪个片区桥最多"),
    ("拒答", "今天天气怎么样"),
]


def judge(expected: str, answer: str, elapsed: float, model_used: bool, route: str) -> tuple[bool, str]:
    mark = "大模型理解" in answer
    if expected == "正则直出":
        ok = route == "rules" and not model_used and not mark
        return ok, "路径与标记正确" if ok else f"route={route} 标记={mark}"
    if expected == "模型兜底":
        ok = route == "llm" and model_used and mark
        return ok, "确实调用并采用了模型结果" if ok else f"route={route} model_used={model_used} 标记={mark}"
    if expected == "反问":
        ok = route == "clarify" and ("请说明想统计什么" in answer or "请告诉我是哪座桥" in answer)
        return ok, "已反问" if ok else f"route={route}，没有反问"
    ok = route == "out_of_scope" and "我还在学习中" in answer
    return ok, "已拒答" if ok else f"route={route}，没有拒答"


def ask_http(base_url: str, question: str) -> dict:
    """走与浏览器完全相同的 /api/ask 接口。"""
    body = json.dumps({"question": question, "source": "db"}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/ask",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=75) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="验证规则 / 大模型 / 反问三条路径")
    parser.add_argument("--url", help="测试正在运行的网页接口，例如 http://127.0.0.1:8771")
    args = parser.parse_args()
    cfg = Config.from_env()
    print("=" * 66)
    print("1. 配置检查")
    print("=" * 66)
    print(f"   大模型开关 : {'开' if cfg.llm_enabled else '关（此时不会有任何模型兜底）'}")
    print(f"   服务地址   : {cfg.llm_endpoint or '—'}")
    print(f"   模型名     : {cfg.llm_model or '—'}")
    online = _service_available(cfg) if cfg.llm_enabled else False
    print(f"   连通性     : {'在线' if online else '离线'}")

    session = None
    if args.url:
        print(f"   测试入口   : {args.url.rstrip('/')}/api/ask（与浏览器相同）")
    else:
        try:
            session = open_db_session(cfg)
        except Exception as exc:
            print(f"\n[ERROR] 连不上数据库：{format_error(exc)}")
            print("        先双击 scripts\\db_start.bat")
            return 2
        print(f"   数据库     : 在线（{session.cfg.host}:{session.cfg.port}/{session.cfg.dbname}）")

    if not online:
        print("\n[WARN] 模型不在线，下面「模型兜底」几项必然失败。")
        print("       检查 config/llm.yaml 的 active 与 base_url，或 python main.py config")

    print()
    print("=" * 66)
    print("2. 逐条验证")
    print("=" * 66)
    passed = failed = 0
    try:
        for expected, question in CASES:
            start = time.perf_counter()
            try:
                data = ask_http(args.url, question) if args.url else session.resolve(question)
                elapsed = time.perf_counter() - start
                answer = data["answer"]
                model_used = data["model_used"]
                route = data["route"]
                ok, why = judge(expected, answer, elapsed, model_used, route)
            except Exception as exc:
                elapsed = time.perf_counter() - start
                answer, model_used, route, ok, why = format_error(exc), False, "error", False, "异常"
            passed += 1 if ok else 0
            failed += 0 if ok else 1
            flag = "[ OK ]" if ok else "[FAIL]"
            actual = {"llm": "大模型", "rules": "正则", "clarify": "反问", "out_of_scope": "拒答"}.get(route, route)
            print(f"{flag} {question}")
            print(f"       预期 {expected} · 实际 {actual} · {elapsed:.2f}s · {why}")
            first = answer.strip().splitlines()[0] if answer.strip() else ""
            print(f"       {first[:70]}")
    finally:
        if session is not None:
            session.close()

    print()
    print("=" * 66)
    print(f"通过 {passed} 项，失败 {failed} 项")
    print("=" * 66)
    if failed and not online:
        print("失败原因是模型不在线，不是代码问题。")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
