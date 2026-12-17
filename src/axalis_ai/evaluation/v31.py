"""Comparaison de copie. Les commandes restent des chaînes de caractères."""
import json
import shlex
import time
from collections import Counter
import torch
from ..training.v3 import rows,ROOT,CK,tokenizer,sha
from ..training.v2 import restore
from ..inference.dialogue import Dialogue
from ..inference.pointer import load
from ..data.v25.build import DIRS,norm
from ..data.v25.check import ALLOWED
from .diagnostic_v3 import pairs

RESERVE = ROOT/"data/reserve-v31.txt"


def fresh():
    paths = ["fjord/avril","dépôt sud/été 57","-brouillon/l'avis","secteur9/zone/lot-202"]
    for line in RESERVE.read_text(encoding="utf8").splitlines():
        key,*templates = line.split("|")
        for t in templates:
            for j,path in enumerate(paths):
                p = path if key in DIRS else path+".txt"
                args = dict(p=p)
                if key in ("head","tail"):
                    args["n"] = [1001,2027,3050,4096][j]
                if key=="grep":
                    args["q"] = ["A*4","fin de série","d'accord","-ALERTE"][j]
                quote = "« {} »" if j%2==0 else '"{}"'
                q = t.format(**{k:quote.format(x) if k!="n" else x for k,x in args.items()})
                command = ALLOWED[key].format(n=args.get("n"),q=shlex.quote(args.get("q","")))
                yield dict(instruction=q,intent=key,args=args,command=command+" "+shlex.quote(p))


def score(data,predict):
    hits,counts = Counter(),Counter()
    start = time.perf_counter()
    for r in data:
        kind = r.get("kind","command")
        label,text = predict(r["instruction"])
        counts[kind] += 1
        if kind!="command":
            hits[kind] += int(label==kind)
            continue
        line = text.split("\n")[0]
        hits[kind] += int(line==r["command"])
        try:
            parts = shlex.split(line)
        except ValueError:
            parts = []
        for k,v in r.get("args",{}).items():
            counts[k] += 1
            hits[k] += int(str(v) in parts)
        if "n" in r.get("args",{}):
            counts["number_command"] += 1
            hits["number_command"] += int(line==r["command"])
    return dict(correct=hits,total=counts,ms=round(1000*(time.perf_counter()-start)/len(data),2))


def main():
    torch.set_num_threads(2)
    model = load()
    hybrid = Dialogue(torch.load(CK/"v2-hybrid.pt",map_location="cpu",weights_only=True))
    tok = tokenizer()
    raw = restore(CK/"v3-micro.pt")
    engines = {"v31":lambda q:model.predict(q)[::2],"hybrid":lambda q:hybrid.predict(q)[::2],
               "micro":lambda q:("raw",tok.decode(raw.generate(tok.prompt(q),80),errors="replace"))}
    new = list(fresh())
    train = {norm(r["instruction"]) for r in rows("train")}
    if len({norm(r["instruction"]) for r in new}-train)!=152:
        raise ValueError("Réserve invalide")
    report = dict(sha256=sha(RESERVE))
    changed = [dict(b,args=dict(a["args"],p=c["args"]["p"])) for a,b,c in pairs()]
    for label,data in (("fresh",new),("changed",changed),("previous",rows("test"))):
        report[label] = {}
        for name,predict in engines.items():
            if label=="previous" and name!="v31":
                continue
            result = score(data,predict)
            report[label][name] = result
            print(label,name,result,flush=True)
    (ROOT/"reports/comparison-v31.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
