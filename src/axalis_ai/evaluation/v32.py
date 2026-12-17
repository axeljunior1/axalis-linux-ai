"""Évaluation sans exécution, sur réserve ciblée et lots historiques."""
from collections import defaultdict
import json
import shlex
import torch
from .v31 import score, fresh
from ..training.v32 import additions, rows, ROOT, CK, augment, sha
from ..inference import context, pointer
from ..data.v25.check import ALLOWED
from ..data.v25.build import norm, DIRS

RESERVE = ROOT/"data/reserve-v32.txt"


def held():
    for line in RESERVE.read_text(encoding="utf8").splitlines():
        key,t = line.split("|")
        for i,p in enumerate(["verger/août","crayon","l'écho/lot 8","archive 67","-atelier/rare","fête"]):
            if key not in DIRS:
                p += ".log"
            args = dict(p=p)
            if key=="grep":
                args["q"] = ["fatal.log","témoin.log","603","salle/été","l'info","-ref"][i]
            if key in ("head","tail"):
                args["n"] = [3151,88,7002,11,14,17][i]
            values = {k:f"« {v} »" if i%2==0 else f'"{v}"' for k,v in args.items()}
            if "n" in args:
                values["n"] = [3151,88,7002,"onze","quatorze","dix-sept"][i]
            command = ALLOWED[key].format(n=args.get("n"),q=shlex.quote(args.get("q","")))
            yield dict(instruction=t.format(**values),intent=key,args=args,
                       command=command+" "+shlex.quote(p),words=i>=3)


def split_check(data):
    train = rows("train")
    known = {norm(r["instruction"]) for source in (train,augment(train),additions(),
             rows("validation"),rows("test"),fresh()) for r in source}
    if len({norm(r["instruction"]) for r in data}-known)!=144:
        raise ValueError("Réserve contaminée")


def memory():
    # Premier exemple de chaque formulation pour la recherche sans copie.
    index = defaultdict(dict)
    train = rows("train")
    for group in (train,augment(train),additions()):
        for r in group:
            if not r.get("args"):
                continue
            key = r["intent"]
            words = frozenset(norm(pointer.parse(r["instruction"])[0]).split())
            cmd = pointer.CARDS[key][0].format(**{k:shlex.quote(str(v)) for k,v in r["args"].items()})
            index[key].setdefault(words,cmd)
    return index


def evaluate(model,data,mem):
    def predict(q):
        kind,_,text = model.predict(q)
        return kind,text
    def retrieve(q):
        kind,key,text = model.predict(q)
        if kind!="answer" or key not in mem:
            return kind,text
        words = set(norm(pointer.parse(q)[0]).split())
        match = max(mem[key],key=lambda s:len(s&words)/len(s|words))
        return kind,mem[key][match]
    out = {}
    for name,predicate in [
        ("all",lambda r:True),("grep",lambda r:r["intent"]=="grep"),
        ("digits",lambda r:"n" in r["args"] and not r["words"]),
        ("words",lambda r:"n" in r["args"] and r["words"]),
        ("other",lambda r:len(r["args"])==1)]:
        out[name] = score([r for r in data if predicate(r)],predict)
    if mem:
        out["retrieval"] = score(data,retrieve)
    out["previous"] = score(rows("test"),predict)
    out["reserve31"] = score(list(fresh()),predict)
    return out


def main():
    torch.set_num_threads(2)
    data = list(held())
    split_check(data)
    mem = memory()
    results = dict(sha256=sha(RESERVE),scores={})
    for name in ("v31","shape-base","shape-extra","context-base","context-extra"):
        model = pointer.load() if name=="v31" else context.load(CK/f"v32-{name}.pt")
        result = evaluate(model,data,mem if name=="context-extra" else None)
        print(name,{k:v["correct"]["command"] for k,v in result.items()})
        results["scores"][name] = result
    (ROOT/"reports/comparison-v32.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
