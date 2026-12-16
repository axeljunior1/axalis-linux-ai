#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd /tmp
mkdir 'lot 1'
touch 'lot 1/.secret' 'lot 1/visible'
printf 'a.b\naxb\nfin ici\n' > '-été 1.txt'
check() {
    [[ "$1" == "$2" && "$1" == "$3" ]] || { echo "Erreur $4"; exit 1; }
    echo "OK $4"
}
check /tmp "$(pwd)" "$(pwd -L)" pwd
check visible "$(ls -- 'lot 1')" "$(ls -1 -- 'lot 1')" ls
check $'.secret\nvisible' "$(ls -A -- 'lot 1')" "$(ls -A1 -- 'lot 1')" hidden
check $'a.b\naxb\nfin ici' "$(cat -- '-été 1.txt')" "$(cat < '-été 1.txt')" cat
check $'a.b\naxb' "$(head -n 2 -- '-été 1.txt')" "$(head --lines=2 -- '-été 1.txt')" head
check $'axb\nfin ici' "$(tail -n 2 -- '-été 1.txt')" "$(tail --lines=2 -- '-été 1.txt')" tail
check 3 "$(wc -l < '-été 1.txt')" "$(wc --lines < '-été 1.txt')" lines
check 4 "$(wc -w < '-été 1.txt')" "$(wc --words < '-été 1.txt')" words
check a.b "$(grep -F -- a.b '-été 1.txt')" "$(grep --fixed-strings -- a.b '-été 1.txt')" grep
check Linux "$(uname -s)" "$(uname --kernel-name)" kernel
arch=$(uname -m)
[[ -n "$arch" ]]
check "$arch" "$arch" "$(uname --machine)" arch
space=$(df -h -- /tmp)
[[ "$space" == *Avail* ]]
check "$space" "$space" "$(df --human-readable -- /tmp)" space
