#!/bin/bash
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
cd "$(dirname "$(realpath "$0")")"
[[ $(id -u) == 0 ]] || { echo "需要本机管理员权限"; exit 1; }
[[ $(id -u user) == 1000 ]]
if (( $# == 0 )); then set -- cam1 cam2; fi
for key in "$@"; do
    case "$key" in
        cam1) bdf=0000:07:00.0; bridge=0000:03:04.0 ;;
        cam2) bdf=0000:06:00.0; bridge=0000:03:03.0 ;;
        *) echo "只支持 cam1 或 cam2" >&2; exit 2 ;;
    esac
    device="/sys/bus/pci/devices/$bdf"
    [[ $(realpath "$device") == "/sys/devices/pci0000:00/0000:00:1a.0/0000:02:00.0/$bridge/$bdf" ]]
    [[ $(cat "$device/vendor") == 0x1912 && $(cat "$device/device") == 0x0014 ]]
    unit="cup-lid-$key"
    install -o root -g root -m 0644 ../../dual/wrist_usb.py "/usr/local/sbin/$unit.py"
    install -o root -g root -m 0644 "$unit.socket" "$unit@.service" /etc/systemd/system/
    systemd-analyze verify /etc/systemd/system/"$unit"{.socket,@.service}
done
systemctl daemon-reload
for key in "$@"; do
    systemctl enable --now "cup-lid-$key.socket"
    systemctl is-active "cup-lid-$key.socket"
done
