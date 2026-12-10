"""一键初始化本地 NCQL 数据库。

做四件事：
  1. 检查数据库是否在跑（没跑会提示先执行 scripts\\db_start.bat）
  2. 创建 viewer_server 库（已存在则跳过）
  3. 执行 scripts/init_db.sql：导入 important_target、派生 quick_reporting
  4. 重建检索索引（python main.py train）

用法：
    python scripts/setup_db.py

前置：先双击 scripts\\db_start.bat 把数据库起起来。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qa_system.config import Config  # noqa: E402

# 连接参数唯一源在 qa_system/config.py 的 DB_CONFIG，经 Config.from_env() 读取；
# PGBIN/PGDATA 是便携版 PostgreSQL 的安装路径，不是连接信息，保留在此。
_cfg = Config.from_env()
PGBIN = Path(r"C:\Users\RC\pgsql\bin")
SQL = ROOT / "scripts" / "init_db.sql"
DBNAME = _cfg.dbname
PGHOST = _cfg.host
PGPORT = str(_cfg.port)
PGUSER = _cfg.user
PGPASSWORD = _cfg.password

# 优先用项目根目录的导出文件，其次用 IDE 目录里的那份
_CSV_CANDIDATES = [
    ROOT / "important_target.csv",
    ROOT / ".idea" / "important_target.csv",
]
CSV = next((p for p in _CSV_CANDIDATES if p.is_file()), _CSV_CANDIDATES[0])

ENV = {**os.environ, "PGPASSWORD": PGPASSWORD, "PGCLIENTENCODING": "UTF8"}
PGDATA = Path(r"C:\Users\RC\pgsql\data")


def psql(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(PGBIN / "psql.exe"), "-h", PGHOST, "-p", PGPORT, "-U", PGUSER, *args],
        env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def start_detached() -> bool:
    """以脱离当前进程树的方式启动 PostgreSQL，用于无人值守场景。"""
    import time

    subprocess.Popen(
        [str(PGBIN / "postgres.exe"), "-D", str(PGDATA), "-p", PGPORT],
        creationflags=0x00000008,  # DETACHED_PROCESS
        close_fds=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(25):
        time.sleep(1)
        if psql("-tAc", "SELECT 1").returncode == 0:
            return True
    return False


def stop_server() -> None:
    subprocess.run(
        [str(PGBIN / "pg_ctl.exe"), "-D", str(PGDATA), "stop", "-m", "fast"],
        env=ENV, capture_output=True,
    )


def main() -> int:
    if not (PGBIN / "psql.exe").is_file():
        print(f"[ERROR] 找不到 psql：{PGBIN}")
        return 2
    if not CSV.is_file():
        print(f"[ERROR] 找不到 CSV：{CSV}")
        return 2

    print("[1/4] 检查数据库连接 ...")
    probe = psql("-tAc", "SELECT 1")
    auto_started = False
    if probe.returncode != 0:
        if "--auto-start" in sys.argv:
            print("      未运行，尝试自动启动 ...")
            if not start_detached():
                print("      启动失败，请检查 C:\\Users\\RC\\pgsql\\pg.log")
                return 2
            auto_started = True
            print("      已启动")
        else:
            print("      连接失败，数据库没在跑。")
            print("      请先双击 scripts\\db_start.bat，或改为：")
            print("      python scripts/setup_db.py --auto-start")
            print(f"      原始错误：{(probe.stderr or '').strip().splitlines()[:1]}")
            return 2
    print("      在线")

    print("[2/4] 检查 / 创建数据库 ...")
    exists = psql("-tAc", f"SELECT 1 FROM pg_database WHERE datname='{DBNAME}'")
    if "1" in (exists.stdout or ""):
        print(f"      {DBNAME} 已存在，将重建表结构")
    else:
        created = psql("-c", f"CREATE DATABASE {DBNAME} WITH ENCODING 'UTF8' TEMPLATE template0")
        if created.returncode != 0:
            print(f"      创建失败：{created.stderr.strip()}")
            return 1
        print(f"      已创建 {DBNAME}")

    print("[3/4] 导入数据（约 6 万行，需要几十秒）...")
    # \copy 不支持 psql 变量，这里把 CSV 路径替换进临时脚本再执行
    rendered = SQL.read_text(encoding="utf-8").replace("{{CSV_PATH}}", CSV.as_posix())
    tmp_sql = SQL.with_name("_init_tmp.sql")
    tmp_sql.write_text(rendered, encoding="utf-8")
    try:
        result = psql("-d", DBNAME, "-f", str(tmp_sql))
    finally:
        tmp_sql.unlink(missing_ok=True)
    if result.stdout.strip():
        print(result.stdout.rstrip())
    if result.returncode != 0:
        print("\n[ERROR] 导入失败：")
        print((result.stderr or "").strip()[:2000])
        return 1

    print("\n[4/4] 重建检索索引 ...")
    subprocess.run([sys.executable, "main.py", "train"], cwd=ROOT, env=ENV)

    if auto_started:
        print("\n正在关闭数据库（数据已落盘，之后双击 db_start.bat 即可再用）...")
        stop_server()

    print("\n完成。下一步：")
    print("    python main.py config        # 确认数据库在线")
    print("    python tests/check.py --db   # 跑全量回归")
    print("    python main.py serve --port 8771")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
