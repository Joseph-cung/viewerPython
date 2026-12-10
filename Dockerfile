# ============================================================================
# NCQL 桥梁问答服务 —— 运行环境镜像
#
# 设计原则（用户要求：所有文件都可以在外部替换，然后映射到 docker 中）：
#   1. 镜像只负责提供 Python 运行时 + 依赖，不把业务配置固化进去；
#   2. 业务代码 / 配置 / 数据 / 缓存全部由 docker-compose.yml 的 volume
#      从宿主机挂载到 /app，改宿主机任意文件即改容器内容，无需重建镜像；
#   3. 镜像内保留一份代码副本作为兜底：单独 docker run 不带挂载也能启动，
#      用 compose 部署时这份副本会被宿主机目录整体覆盖。
#
# 构建：  docker compose build
# 启动：  docker compose up -d
# ============================================================================

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# 依赖先装（利用镜像层缓存）。容器启动时 entrypoint 会按挂载进来的
# requirements.txt 再复核一次，因此外部改依赖也能生效。
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 内置代码副本（兜底）。compose 用 .:/app 挂载时会整体覆盖它。
COPY . /app

# 启动钩子放到镜像系统目录，确保不会被 /app 的挂载覆盖。
COPY docker-entrypoint.sh /usr/local/bin/ncql-qa-entrypoint
RUN chmod +x /usr/local/bin/ncql-qa-entrypoint

EXPOSE 8771

ENTRYPOINT ["/usr/local/bin/ncql-qa-entrypoint"]
CMD ["python", "main.py", "serve", "--port", "8771"]
