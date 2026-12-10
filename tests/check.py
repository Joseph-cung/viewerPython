"""回归检查脚本。

用法：
    python tests/check.py            只跑解析层用例（不需要数据库）
    python tests/check.py --db       连库跑全部（含真实数字）

解析层验证「问句 -> 意图 / 分组维度 / SQL 片段」，用的是与线上一致的
Roles 模拟值；answer 层验证真实数字，需要 PostgreSQL 在跑。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import yaml

from qa_system.config import Config
from qa_system.db import Roles, load_index
from qa_system.engine import build_query
from qa_system.nlp import parse, snapshot

CASES = Path(__file__).resolve().parent / "cases.yaml"
SPECIAL_INTENTS = {"out_of_scope", "need_bridge", "need_topic", "explain", "identity", "read_only", "manager_contact"}


def mock_roles(cfg: Config) -> Roles:
    """与 db.detect_roles 在真实库上的产物保持一致。

    真实库没有 bridge_name 列，桥名取 title + fields.bridgeName；
    也没有独立城市列，城市由 address 前缀推断。
    """
    level = f"CAST(NULLIF(fields ->> 'hiddenLevel', '') AS INTEGER)"
    return Roles(
        name_column="title",
        code_column="code",
        problem_column=None,
        problem_type="expr",
        problem_expr=f"COALESCE({level} >= {cfg.problem_min_level}, FALSE)",
        review_column=None,  # 真实库无 review 列；核查状态在 fields->>'review'
        coordinate_column="center",
        anomaly_expr="(fields ? 'insarImage')",
        region_column="address",
        city_column=None,
        time_column="created_at",
        json_column="fields",
        name_expr="COALESCE((fields ->> 'bridgeName'), split_part(title::text, ' ', 1))",
        code_expr="COALESCE(code::text, (fields ->> 'bridgeCode'))",
    )


def check_plan(plan, case: dict, sql: str) -> list[str]:
    errors: list[str] = []

    expected_intent = case.get("intent")
    if expected_intent and plan.intent != expected_intent:
        errors.append(f"意图应为 {expected_intent}，实际 {plan.intent}")

    if "group_by" in case and plan.group_by != case["group_by"]:
        errors.append(f"分组维度应为 {case['group_by']}，实际 {plan.group_by}")

    if case.get("ratio") and not plan.ratio:
        errors.append("应标记为计算占比，实际未标记")

    for key in ("anomaly", "problem", "review", "manager", "phone", "abandoned", "remedy_progress", "limit"):
        if key in case and getattr(plan, key) != case[key]:
            errors.append(f"{key} 应为 {case[key]}，实际 {getattr(plan, key)}")

    for fragment in case.get("filters_contain", []):
        labels = " | ".join(f.label for f in plan.filters)
        if fragment not in labels:
            errors.append(f"筛选条件缺少 {fragment!r}，实际 [ {labels} ]")

    for fragment in case.get("sql_has", []):
        if fragment not in sql:
            errors.append(f"SQL 缺少片段 {fragment!r}")

    for fragment in case.get("sql_not", []):
        if fragment in sql:
            errors.append(f"SQL 不应出现 {fragment!r}")
    return errors


def run_parse(cases: list[dict], cfg: Config) -> tuple[int, int]:
    roles = mock_roles(cfg)
    index = load_index(cfg) or {}
    passed = failed = 0

    print("\n== 解析层（不需要数据库）==")
    for case in cases:
        question = case["q"]
        context = None
        if case.get("context_of"):
            # 多轮承接用例：先把上一问解析并打快照，再带着上下文解析本句
            ctx_plan = parse(case["context_of"], cfg, roles, index)
            context = snapshot(ctx_plan)
        plan = parse(question, cfg, roles, index, context=context)
        if plan.intent in SPECIAL_INTENTS:
            sql = ""
        else:
            sql, _ = build_query(plan, cfg, roles, dialect="postgres")
        errors = check_plan(plan, case, sql)
        if case.get("context_of") and context is None:
            errors.append(f"上一问「{case['context_of']}」无法生成上下文快照")

        if errors:
            failed += 1
            print(f"[FAIL] {question}")
            for err in errors:
                print(f"       - {err}")
            print(f"       SQL: {' '.join(sql.split())[:150]}")
        else:
            passed += 1
            print(f"[ OK ] {question}")

    return passed, failed


def run_answer(cases: list[dict], cfg: Config) -> tuple[int, int, int]:
    from qa_system.app import format_error, open_db_session

    print("\n== 回答层（需要数据库）==")
    try:
        session = open_db_session(cfg)
    except Exception as exc:
        print(f"[SKIP] 无法连接数据库：{format_error(exc)}")
        print("       先双击 scripts\\db_start.bat，或只跑解析层：python tests/check.py")
        return 0, 0, 0

    passed = failed = skipped = 0
    try:
        for case in cases:
            question = case["q"]
            gap = case.get("known_gap")
            if gap:
                skipped += 1
                print(f"[GAP ] {question}")
                print(f"       {gap}")
                continue
            expected = case["expect"]
            try:
                answer = session.ask(question)
            except Exception as exc:
                failed += 1
                print(f"[FAIL] {question}")
                print(f"       - 查询异常：{format_error(exc)}")
                continue
            if expected in answer:
                passed += 1
                print(f"[ OK ] {question}")
            else:
                failed += 1
                print(f"[FAIL] {question}")
                print(f"       - 期望包含 {expected!r}")
                print(f"       - 实际：{answer.strip()[:160]}")
    finally:
        session.close()
    return passed, failed, skipped


def main() -> int:
    data = yaml.safe_load(CASES.read_text(encoding="utf-8")) or {}
    cfg = Config.from_env()

    total_pass = total_fail = total_gap = 0
    if data.get("parse"):
        p, f = run_parse(data["parse"], cfg)
        total_pass += p
        total_fail += f

    if "--db" in sys.argv and data.get("answer"):
        p, f, g = run_answer(data["answer"], cfg)
        total_pass += p
        total_fail += f
        total_gap += g

    print("\n" + "=" * 60)
    print(f"通过 {total_pass} 项，失败 {total_fail} 项，数据缺口跳过 {total_gap} 项")
    if len(sys.argv) <= 1:
        print("（只跑了解析层；连库验证加 --db）")
    print("=" * 60)
    return 1 if total_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
