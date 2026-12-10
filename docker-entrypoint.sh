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

exec "$@"
