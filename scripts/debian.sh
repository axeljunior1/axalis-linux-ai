#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd /tmp
printf 'alpha\nalpha\nbeta\n' > notes.txt
printf 'vacances\n' > 'mon été.txt'
touch .cachetest
check() {
    if ! [[ $result =~ $2 ]]; then
        printf 'Échec %s : %q\n' "$1" "$result" >&2
        exit 1
    fi
    echo "OK $1"
}
# 1
result=$(pwd)
check 1 '^/tmp$'
# 2
result=$(ls -A)
check 2 '^\.cachetest
mon été.txt
notes.txt$'
# 3
result=$(cat -- notes.txt)
check 3 '^alpha
alpha
beta$'
# 4
result=$(head -n 1 -- notes.txt)
check 4 '^alpha$'
# 5
result=$(tail -n 1 -- notes.txt)
check 5 '^beta$'
# 6
result=$(wc -l < notes.txt)
check 6 '^3$'
# 7
result=$(wc -w < notes.txt)
check 7 '^3$'
# 8
result=$(wc -c < notes.txt)
check 8 '^17$'
# 9
result=$(grep -nF -- beta notes.txt)
check 9 '^3:beta$'
# 10
result=$(grep -cF -- alpha notes.txt)
check 10 '^2$'
# 11
result=$(sort -u -- notes.txt)
check 11 '^alpha
beta$'
# 12
result=$(uniq -c -- notes.txt)
check 12 '^ *2 alpha
 *1 beta$'
# 13
result=$(stat -c %s -- notes.txt)
check 13 '^17$'
# 14
result=$(find . -type f -name '*.txt')
result=$(printf '%s\n' "$result" | sort)
check 14 '^\./mon été.txt
\./notes.txt$'
# 15
result=$(cat -- 'mon été.txt')
check 15 '^vacances$'
# 16
result=$(uname -s)
check 16 '^Linux$'
# 17
result=$(uname -m)
check 17 '^[[:alnum:]_-]+$'
# 18
result=$(df -h /)
check 18 'Avail'
# 19
result=$(du -s -- notes.txt)
check 19 '^[0-9]+[[:space:]]+notes.txt$'
# 20
result=$(whoami)
check 20 '^nobody$'
# 21
result=$(id -u)
check 21 '^65534$'
# 22
result=$(id -g)
check 22 '^65534$'
# 23
result=$(groups)
check 23 '^nogroup$'
# 24
result=$(date +%F)
check 24 '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'
# 25
result=$(date -u +%T)
check 25 '^[0-9]{2}:[0-9]{2}:[0-9]{2}$'
# 26
result=$(echo bonjour)
check 26 '^bonjour$'
tar -cf archive.tar notes.txt
gzip -c notes.txt > notes.txt.gz
# 27
result=$(tar -tf archive.tar)
check 27 '^notes.txt$'
# 28
result=$(gzip -dc -- notes.txt.gz)
check 28 '^alpha
alpha
beta$'
# 29
result=$(gunzip -c -- notes.txt.gz)
check 29 '^alpha
alpha
beta$'
# 30
result=$(dpkg -s bash)
check 30 'Status: install ok installed'
# 31
result=$(apt list --installed bash)
check 31 'bash/'
test -s notes.txt.gz
