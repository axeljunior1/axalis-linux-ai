"""Vérification en conteneur des références générées à partir de gabarits fixes."""
import shlex
import subprocess
from .check_debian import IMAGE
from src.axalis_ai.data.v2 import generate

# Ne jamais injecter de texte libre ou de sortie du modèle dans le script.
ALLOWED = dict(pwd="pwd",arch="uname -m",kernel="uname -s",ls="ls -- {p}",
               hidden="ls -A -- {p}",cat="cat -- {p}",head="head -n {n} -- {p}",
               tail="tail -n {n} -- {p}",space="df -h -- {p}",lines="wc -l < {p}",
               words="wc -w < {p}",grep="grep -F -- {q} {p}")
script = ["""set -euo pipefail
export LC_ALL=C
cd /tmp
seq 1 50 | sed 's/^/ligne /' > source
"""]
for i,r in enumerate(generate()):
    if "command" not in r:
        continue
    a = {k:shlex.quote(str(v)) for k,v in r["args"].items()}
    k = r["intent"]
    command = ALLOWED[k].format(**a)
    if command != r["command"]:
        raise ValueError(i)
    p = a.get("p")
    script.append(f"echo {i} >&2")
    if k in ("ls","hidden","space"):
        # Les chemins /mnt fictifs sont redirigés vers le tmpfs.
        if p.startswith("/mnt/") or p.startswith("'/mnt/"):
            path = shlex.quote("/tmp/mnt/"+r["args"]["p"][5:])
            command = ALLOWED[k].format(p=path)
            p=path
        script.append(f"mkdir -p -- {p}")
        if k=="space":
            script.append(f"{command} | grep -q Avail")
            continue
        script.append(f"touch -- {p}/.secret {p}/ok")
        expect = "ok" if k=="ls" else ".secret\nok"
    elif k=="pwd":
        expect="/tmp"
    elif k=="kernel":
        expect="Linux"
    elif k=="arch":
        script.append(f'test -n "$({command})"')
        continue
    elif k=="grep":
        expect="motif "+r["args"]["q"]
        script.append(f"printf '%s\\n' autre {shlex.quote(expect)} > {p}")
    else:
        script.append(f"cp -- source {p}")
        lines=[f"ligne {j}" for j in range(1,51)]
        if k=="head":
            lines=lines[:r["args"]["n"]]
        elif k=="tail":
            lines=lines[-r["args"]["n"]:]
        expect = "100" if k=="words" else "50" if k=="lines" else "\n".join(lines)
    script.append(f'test "$({command})" = {shlex.quote(expect)}')
script.append("echo OK")
result=subprocess.run(["docker","run","--rm","--pull=never","--network=none",
    "--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--user=65534:65534",
    "--pids-limit=32","--memory=128m","--cpus=1","--tmpfs=/tmp:rw,noexec,nosuid,size=8m,mode=1777",
    "-i",IMAGE,"timeout","40","bash","--noprofile","--norc","-s"],
    input=("\n".join(script)+"\n").encode(),capture_output=True,timeout=60)
print(result.returncode,result.stdout,result.stderr.splitlines()[-4:])
result.check_returncode()
