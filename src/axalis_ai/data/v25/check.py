"""Vérifie les références reconstruites, jamais les sorties du modèle."""
import hashlib
import itertools
import json
import subprocess
from shlex import quote

from .build import ROOT, SETS, OUT, REPORT, DIRS, sha

FIXED = dict(pwd="pwd", arch="uname -m", kernel="uname -s", user="whoami",
             memory="free -h", uptime="uptime -p", hostname="hostname", date="date",
             kernel_release="uname -r", devices="lsblk", processes="ps -ef")
ALLOWED = dict(ls="ls --", hidden="ls -A --", cat="cat --", lines="wc -l <",
               words="wc -w <", bytes="wc -c <", sort="sort --", unique="sort -u --",
               runs="uniq -c --", stat="stat --", usage="du -sh --", hash="sha256sum --",
               basename="basename --", dirname="dirname --", numbered="cat -n --",
               space="df -h --", head="head -n {n} --", tail="tail -n {n} --",
               grep="grep -F -- {q}")


def checked(row):
    key, args = row["intent"], row["args"]
    if key in FIXED:
        cmd = FIXED[key]
    else:
        p = args["p"]
        n, q = args.get("n",1), args.get("q","x")
        if (len(p.split("/")) != 2 or any(x in (".","..","") for x in p.split("/"))
                or type(n) is not int or not 1 <= n <= 100 or not q
                or any(c in p+q for c in "\r\n\0")):
            raise ValueError("Argument interdit")
        cmd = ALLOWED[key].format(n=n,q=quote(q))+" "+quote(p)
    if cmd != row["command"] or cmd+"\n"+row["explanation"] != row["response"]:
        raise ValueError(row["id"])
    return cmd


def fixture(p, pattern):
    lines = ["Zulu", "été matin", "été matin", "Alpha", "Zulu", "motif "+pattern]
    lines += [f"entrée {i}" for i in range(100)]
    content = "\n".join(lines)+"\n"
    blob = content.encode()
    directory, name = p.split("/")
    answers = dict(cat=content.rstrip("\n"), words=str(len(content.split())),
        lines=str(len(lines)), bytes=str(len(blob)), grep="\n".join(line for line in lines if pattern in line),
        sort="\n".join(sorted(lines)), unique="\n".join(sorted(set(lines))),
        runs="\n".join(f"{len(list(g)):7} {v}" for v,g in itertools.groupby(lines)),
        numbered="\n".join(f"{i:6}\t{v}" for i,v in enumerate(lines,1)),
        basename=name, dirname=directory, hash=hashlib.sha256(blob).hexdigest()+"  "+p,
        ls="normal", hidden=".cache\nnormal")
    return lines, answers, content


def script(rows):
    tasks = {checked(r):r for r in rows if r["kind"]=="command"}
    patterns = {r["args"]["p"]:r["args"]["q"] for r in tasks.values() if r["intent"]=="grep"}
    data = {p:fixture(p,q) for p,q in patterns.items()}
    code = ["set -eu", "export LC_ALL=C", "cd /tmp"]
    for p, (_,_,content) in data.items():
        code += ["mkdir -p -- "+quote(p.split("/")[0]), "printf %s "+quote(content)+" > "+quote(p)]
    for p in sorted({r["args"]["p"] for r in tasks.values() if r["intent"] in DIRS}):
        code += ["mkdir -p -- "+quote(p), "touch -- "+quote(p+"/normal")+" "+quote(p+"/.cache")]
    exact = dict(pwd="/tmp", kernel="Linux", hostname="axalis-demo", user="nobody",
                 ls="normal", hidden=".cache\nnormal")
    contains = dict(stat="Size:", usage="\t", space="Avail", devices="NAME",
                    processes="UID", memory="Mem:", uptime="up")
    for number,(cmd,row) in enumerate(tasks.items()):
        key, args = row["intent"],row["args"]
        expected = exact.get(key)
        if key in ALLOWED and key not in DIRS:
            lines, answers, _ = data[args["p"]]
            n = args.get("n",1)
            expected = answers.get(key)
            if key in ("head","tail"):
                expected = "\n".join(lines[:n] if key=="head" else lines[-n:])
        condition = '-n "$got"'
        if expected is not None:
            condition = '"$got" == '+quote(expected)
        elif key in contains:
            condition = '"$got" == *'+quote(contains[key])+'*'
        code += [f"got=$({cmd})", f"[[ {condition} ]] || {{ echo échec-{number}-{key} >&2; exit 1; }}"]
    return "\n".join(code)+"\n", len(tasks)


def run():
    report = json.loads(REPORT.read_bytes())
    rows = []
    for split in SETS:
        path = OUT/(split+".jsonl")
        if sha(path) != report[split]["sha256"]:
            raise ValueError(split)
        rows.extend(map(json.loads,path.read_bytes().splitlines()))
    source,count = script(rows)
    image = subprocess.check_output(["docker","image","inspect","--format={{.Id}}",
                                     "axalis-v21-check"],text=True).strip()
    options = ("docker run --rm --pull=never -i --network=none --read-only --cap-drop=ALL "
               "--user=65534:65534 --hostname=axalis-demo --memory=192m --pids-limit=32 "
               "--cpus=1 --tmpfs=/tmp:rw,noexec,nosuid,size=32m,mode=1777").split()
    subprocess.run(options+[image,"timeout","150","bash","-s"],input=source.encode(),
                   check=True,timeout=170)
    result = dict(image=image, corpus_report_sha256=sha(REPORT), distinct_commands=count,
                  command_rows=sum(r["kind"]=="command" for r in rows))
    print(result)
    (ROOT/"reports/check-v25.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())


if __name__ == "__main__":
    run()
