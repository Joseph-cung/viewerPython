#!/bin/sh
# ============================================================================
# 容器启动钩子：放在镜像 /usr/local/bin，不会被 /app 的挂载覆盖。
# ============================================================================
set -e

# 清理宿主机带进来的 Python 字节码缓存（跨平台 magic number 不兼容）
find /app -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true

# 以挂载进来的 requirements.txt 为准复核依赖（镜像已预装，通常秒级完成）。
# 这样连"依赖文件"也做到了外部可替换。
if [ -f /app/requirements.txt ]; then
    pip install -q -r /app/requirements.txt
fi

# 自动训练索引：首次部署（qa-cache 为空）时连库建索引，保证地名/桥名检索开箱即用。
# 已有索引则跳过，重启秒级完成。训练失败不阻断服务启动（数据库暂不可达时可稍后手动 train）。
CACHE_DIR="${QA_CACHE_DIR:-/app/.qa_cache}"
if ! ls "$CACHE_DIR"/qa_index_*.json >/dev/null 2>&1; then
    echo "[entrypoint] 未检测到训练索引，正在从数据库自动训练..."
    (cd /app && python main.py train) || echo "[entrypoint] 自动训练失败（数据库可能暂不可达），服务将以空索引启动"
fi

exec "$@"
