#!/usr/bin/env bash
set -u

# Recover the dedicated robot/camera NIC after an Intel I226-V PCIe link loss.
# The watchdog only acts when every device on the isolated 172.16.0.0/24
# segment is unreachable for several consecutive checks.
IFACE="enp10s0"
CONNECTION="ur"
PCI_DEVICE="0000:0a:00.0"
FAIL_THRESHOLD=3
CHECK_INTERVAL_S=10
RECOVERY_COOLDOWN_S=300
ENDPOINTS=("172.16.0.5" "172.16.0.8" "172.16.0.31")

log() {
    logger -t ur-network-watchdog -- "$*"
    printf '%s\n' "$*"
}

all_endpoints_down() {
    local endpoint
    for endpoint in "${ENDPOINTS[@]}"; do
        if ping -I "$IFACE" -c 1 -W 1 "$endpoint" >/dev/null 2>&1; then
            return 1
        fi
    done
    return 0
}

recover_nic() {
    local pci_path="/sys/bus/pci/devices/$PCI_DEVICE"
    local now last=0
    now=$(date +%s)
    if [[ -r /run/ur-network-watchdog.last-recovery ]]; then
        read -r last < /run/ur-network-watchdog.last-recovery || last=0
    fi
    if (( now - last < RECOVERY_COOLDOWN_S )); then
        log "网络全断但仍在恢复冷却期，跳过本次重置"
        return
    fi

    printf '%s\n' "$now" > /run/ur-network-watchdog.last-recovery
    log "检测到三台设备连续不可达，重新枚举 PCI 网卡 $PCI_DEVICE"
    nmcli connection down "$CONNECTION" >/dev/null 2>&1 || true
    ip link set "$IFACE" down >/dev/null 2>&1 || true
    if [[ -w "$pci_path/remove" ]]; then
        printf '1\n' > "$pci_path/remove"
    else
        log "PCI remove 节点不存在：$pci_path/remove"
        return
    fi
    sleep 2
    printf '1\n' > /sys/bus/pci/rescan
    sleep 5
    nmcli connection up "$CONNECTION" >/dev/null 2>&1 || true
    log "PCI 网卡恢复流程结束，等待下一轮连通性检查"
}

failures=0
while :; do
    if ! ip link show "$IFACE" >/dev/null 2>&1; then
        failures=$((failures + 1))
    elif all_endpoints_down; then
        failures=$((failures + 1))
    else
        failures=0
    fi

    if (( failures >= FAIL_THRESHOLD )); then
        recover_nic
        failures=0
    fi
    sleep "$CHECK_INTERVAL_S"
done
