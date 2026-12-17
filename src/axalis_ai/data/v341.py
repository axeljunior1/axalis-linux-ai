"""Nouvelles familles réservées et supervision de segments par indices de caractères."""
import json
import re
import shlex
import subprocess
from collections import Counter
from .v34 import ROOT, FORM, DIRS, read, sha, norm
from .v25.check import script

DATA = ROOT/"data/processed/v341"
LOCK = ROOT/"reports/corpus-v341.json"
SOURCE = ROOT/"data/reserve-v341.txt"
ROLES = ("p","n","q")


def spans(row):
    text = row["instruction"]
    result = {}
    for key,val in row["args"].items():
        if key=="n":
            continue
        i = next(m.start() for m in re.finditer(re.escape(val),text)
                 if not any(a<=m.start()<b for a,b in result.values()))
        result[key] = (i,i+len(val))
    if "n" in row["args"]:
        matches = [m.span() for m in re.finditer(r"\b"+str(row["args"]["n"])+r"\b",text)
                   if not any(a<=m.start()<b for a,b in result.values())]
        if len(matches)==2 and row["args"]["n"]==1:
            matches = matches[-1:]
        if len(matches)!=1:
            raise ValueError(text)
        result["n"] = matches[0]
    return result


def command(key,args):
    return FORM[key][0].format(**{k:shlex.quote(str(v)) for k,v in args.items()})


def training():
    for i,r in enumerate(read("train")):
        if not r.get("args"):
            yield r
            continue
        args = r["args"]
        old = args["p"]
        path = re.sub(r"-1(?=\.|$)","",old) if i>=5098 else old
        path = re.sub(r"-2(?=\.|$)","-bis",path) if i>=5098 else path
        q = r["instruction"].replace(old,path)
        if i%4==0 and not re.search(r"\s|'",path):
            for fmt in ('"{}"','« {} »','“{}”'):
                q = q.replace(fmt.format(path),path)
        args = dict(args,p=path)
        cmd = command(r["intent"],args)
        yield dict(r,instruction=q,args=args,command=cmd,response=cmd+"\n"+r["explanation"])


def reserved(part):
    names = ("jonc.txt|pré.md|lot 34.log|l'aube.csv|bleu-9.txt|résumé été.log|tome.txt|essai2.log|test-final.csv|liste.md",
             "rubis.log|épice.txt|série 56.md|l'ami.csv|corail-8.txt|été bleu.md|rose.log|page7.txt|test-jour.csv|bloc.md")[part].split("|")
    for line in SOURCE.read_text(encoding="utf8").splitlines():
        key,*templates = line.split("|")
        for i,name in enumerate(names):
            directory = ("cascade","falaise")[part]
            p = (["", "lot 5 ", "-zone-"][i%3]+directory+"/"+name)
            if key in DIRS:
                p = p.rsplit(".",1)[0]
            args = dict(p=p)
            if key in ("head","tail"):
                args["n"] = 20+part*30+i
            if key=="grep":
                args["q"] = ("J" if not part else "R")+["test","a.b","-info","l'été","total.log","mot clé","[Z]","4","x*y","nom.csv"][i]
            fmt = ('« {} »','"{}"','“{}”')[i%3]
            values = {k:fmt.format(v) if k!="n" else v for k,v in args.items()}
            if i in (0,6,9):
                values["p"] = p
            q = templates[part].format(**values)
            cmd = command(key,args)
            detail = FORM[key][1].format(**args)
            yield dict(id=f"{part}-{key}-{i}",kind="command",intent=key,instruction=q,args=args,
                       command=cmd,explanation=detail,response=cmd+"\n"+detail)


def load(name):
    meta = json.loads(LOCK.read_bytes())
    path = DATA/(name+".jsonl")
    if sha(path)!=meta[name]["sha"]:
        raise ValueError(name)
    return list(map(json.loads,path.read_bytes().splitlines()))


def build():
    DATA.mkdir(exist_ok=True,parents=True)
    stats = dict(source=sha(SOURCE))
    questions,paths,shapes = set(),{},{}
    all_rows = []
    for split,data in (("train",list(training())),("validation",list(reserved(0))),("test",list(reserved(1)))):
        for row in data:
            text = row["instruction"]
            q = norm(text)
            if q in questions:
                raise ValueError(q)
            questions.add(q)
            if row.get("args"):
                row["spans"] = spans(row)
                path = row["args"]["p"]
                masked = text
                for a,b in sorted(row["spans"].values(),reverse=True):
                    masked = masked[:a]+" ARG "+masked[b:]
                if paths.setdefault(path,split)!=split or shapes.setdefault(norm(masked),split)!=split:
                    raise ValueError(text)
        path = DATA/(split+".jsonl")
        path.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data).encode())
        stats[split] = dict(rows=len(data),sha=sha(path),kinds=Counter(r["kind"] for r in data))
        all_rows.extend(data)
    LOCK.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    print(stats,flush=True)
    verify(all_rows,LOCK,"check-v341.json")


def verify(all_rows,lock,name):
    source,count = script(all_rows)
    image = subprocess.check_output(["docker","image","inspect","--format={{.Id}}",
                                     "axalis-v21-check"],text=True).strip()
    options = ("docker run --rm --pull=never -i --network=none --read-only --cap-drop=ALL "
               "--user=65534:65534 --hostname=axalis-demo --memory=192m --pids-limit=32 "
               "--cpus=1 --tmpfs=/tmp:rw,noexec,nosuid,size=48m,mode=1777").split()
    subprocess.run(options+[image,"timeout","420","bash","-s"],input=source.encode(),
                   check=True,timeout=440)
    record = dict(corpus=sha(lock),distinct=count,image=image)
    (ROOT/"reports"/name).write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(record)


if __name__=="__main__":
    build()
