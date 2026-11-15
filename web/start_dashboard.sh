#!/usr/bin/env bash
# ============================================================
# ACOS Dashboard 统一启动脚本
#
# 唯一实例由 systemd 单元 zt-lab-web.service 管理 (端口 50168)。
# 本脚本不再自行 nohup 启动 streamlit, 避免出现第二个进程抢占端口。
#
# 用法: bash web/start_dashboard.sh [restart|start|stop|status]
# ============================================================
set -euo pipefail

SERVICE="zt-lab-web.service"
PORT=50168
HEALTH_URL="http://127.0.0.1:${PORT}/_stcore/health"
ACTION="${1:-restart}"

case "${ACTION}" in
    restart) CTL="restart" ;;
    start)   CTL="start" ;;
    stop)    CTL="stop" ;;
    status)  CTL="status" ;;
    *)
        echo "用法: bash $0 [restart|start|stop|status]" >&2
        exit 2
        ;;
esac

# systemd 系统级单元需要 root 权限
if [ "$(id -u)" -eq 0 ]; then
    systemctl "${CTL}" "${SERVICE}"
elif sudo -n true 2>/dev/null; then
    sudo -n systemctl "${CTL}" "${SERVICE}"
else
    echo "错误: 需要 root 权限, 请执行: sudo systemctl ${CTL} ${SERVICE}" >&2
    exit 1
fi

if [ "${CTL}" = "status" ]; then
    systemctl status "${SERVICE}" --no-pager || true
    exit 0
fi

if [ "${CTL}" = "stop" ]; then
    echo "[ok] Dashboard 已停止"
    exit 0
fi

# 健康检查 (最多 30s)
for i in $(seq 1 30); do
    if curl -sf "${HEALTH_URL}" > /dev/null 2>&1; then
        echo "[ok] Dashboard 就绪: http://192.168.50.168:${PORT}/"
        echo "     唯一实例由 ${SERVICE} 管理, 请勿手动运行 streamlit"
        exit 0
    fi
    sleep 1
done

echo "错误: 30s 内服务未就绪, 查看日志: journalctl -u ${SERVICE} -n 50" >&2
exit 1
