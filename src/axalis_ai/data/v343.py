"""Réserves séparées par phrase et par dossier pour la consolidation."""
import json
from collections import Counter
from .v342 import ROOT, FORM, VARIABLE, create, load, read, sha, norm, verify, command
from .v341 import DIRS

OUT = ROOT/"data/processed/v343"
LOCK = ROOT/"reports/corpus-v343.json"
SOURCE = ROOT/"data/extra-v343.txt"
RESERVE = ROOT/"data/reserve-v343.txt"


def generate(part):
    source = RESERVE if part else SOURCE
    for j,line in enumerate(source.read_text(encoding="utf8").splitlines()):
        key,*templates = line.split("|")
        if not part:
            for n,t in enumerate(templates):
                for i,prefix in enumerate(("Je souhaite voir","Affiche","Je demande","Je cherche",
                                           "Est-ce possible de voir","J’aimerais obtenir")):
                    yield create(key,f"{prefix} {t} ?",0,j*100+n*10+i)
            continue
        if key in FORM and key not in VARIABLE:
            yield create(key,templates[part-1],part,0)
            continue
        for i in range(10 if key in VARIABLE else 5):
            t = templates[(part-1)*2+i//5] if key in VARIABLE else templates[part-1]
            root = ("grenier","rivage")[part-1]
            leaf = ("brise.log","l'été.txt","juin 24.csv","cèdre.md","infos-6.txt",
                    "fil.csv","note 12.txt","brouillon.md","aide.log","soir.txt")[i]
            path = ("zone 9 " if i in (3,7) else "")+root+"/"+leaf
            if key in DIRS:
                path = path.rsplit(".",1)[0]
            args = dict(p=path)
            if "{n}" in t:
                args["n"] = 20*part+i+8
            if "{q}" in t:
                args["q"] = ("avis.log","[BLEU]","-F","mer calme","l'info","v3.2","A*B",
                             "étoile","x/y","612")[i]
            quote = ('« {} »','"{}"','“{}”')[i%3]
            q = t.format(**{k:v if k=="n" or (k=="p" and i in (0,5)) else quote.format(v)
                            for k,v in args.items()})
            r = dict(instruction=q,case=i,id=f"{part}-{j}-{i}")
            if key not in FORM:
                yield dict(r,kind=key)
            else:
                cmd = command(key,args)
                detail = FORM[key][1].format(**args)
                yield dict(r,kind="command",intent=key,args=args,command=cmd,explanation=detail,
                           response=cmd+"\n"+detail)


def fetch(name):
    path = OUT/(name+".jsonl")
    if json.loads(LOCK.read_bytes())[name]["sha"]!=sha(path):
        raise ValueError(name)
    return list(map(json.loads,path.read_bytes().splitlines()))


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    stats = dict(source=sha(SOURCE),reserve=sha(RESERVE))
    known = load("train")+read("extra")+read("validation")+read("test")
    seen = {norm(r["instruction"]) for r in known}
    paths = {r["args"]["p"]:0 for r in known if r.get("args")}
    cases = []
    for part,name in enumerate(("extra","validation","test")):
        data = list(generate(part))
        for r in data:
            text = norm(r["instruction"])
            if text in seen:
                raise ValueError(text)
            seen.add(text)
            p = r.get("args",{}).get("p")
            if p and paths.setdefault(p,part)!=part:
                raise ValueError(p)
        kinds = Counter(r["kind"] for r in data)
        if part and kinds!=dict(command=201,decline=20,clarify=20):
            raise ValueError(kinds)
        path = OUT/(name+".jsonl")
        path.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data).encode())
        stats[name] = dict(sha=sha(path),rows=len(data),kinds=kinds)
        cases.extend(data)
    LOCK.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    print(stats,flush=True)
    verify(cases,LOCK,"check-v343.json")


if __name__=="__main__":
    build()
