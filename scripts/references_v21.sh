#!/bin/bash
set -euo pipefail
export LC_ALL=C
test "$(whoami)" = nobody
free -h | grep -q '^Mem:'
uptime -p | grep -q '^up'
test "$(hostname)" = axalis-demo
test -n "$(date)"
test -n "$(uname -r)"
lsblk | grep -q 'NAME'
ps -ef | grep -q 'UID'
echo '8/8'
