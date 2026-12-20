"""Lot final distinct et réutilisation de la validation V3.4.3."""
import json
from .v343 import ROOT, VARIABLE, FORM, sha, create, load, read, fetch as previous, norm, verify

OUT = ROOT/"data/processed/v344"
LOCK = ROOT/"reports/corpus-v344.json"


def generate(test):
    source = ROOT/("data/test-v344.txt" if test else "data/extra-v344.txt")
    for j,line in enumerate(source.read_text(encoding="utf8").splitlines()):
        key,*templates = line.split("|")
        if test:
            for i in range(10 if key in VARIABLE else 1 if key in FORM else 5):
                row = create(key,templates[i//5],2,i,folder="lagune")
                row["id"] = f"test-{j}-{i}"
                yield row
        else:
            for n,t in enumerate(templates):
                for i,prefix in enumerate(("Montre","Je voudrais","Peux-tu afficher","Je veux obtenir",
                                           "Pour mon rapport il me faut","Donne-moi")):
                    yield create(key,f"{prefix} {t}",0,j*100+n*10+i,folder="vallon")


def fetch(name):
    path = OUT/(name+".jsonl")
    if json.loads(LOCK.read_bytes())[name]["sha"]!=sha(path):
        raise ValueError(name)
    return list(map(json.loads,path.read_bytes().splitlines()))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    known = load("train")+sum((read(k)+previous(k) for k in ("extra","validation","test")),[])
    seen = {norm(r["instruction"]) for r in known}
    paths = {r["args"]["p"] for r in known if r.get("args")}
    stats = {"validation":sha(ROOT/"data/processed/v343/validation.jsonl")}
    cases = []
    for name in ("extra","test"):
        data = list(generate(name=="test"))
        new = set()
        for row in data:
            text = norm(row["instruction"])
            path = row.get("args",{}).get("p")
            if text in seen or path in paths:
                raise ValueError(text)
            seen.add(text)
            if path:
                new.add(path)
        paths.update(new)
        target = OUT/(name+".jsonl")
        target.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data).encode())
        stats[name] = dict(rows=len(data),sha=sha(target))
        cases.extend(data)
    LOCK.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    print(stats,flush=True)
    verify(cases,LOCK,"check-v344.json")


if __name__=="__main__":
    main()
