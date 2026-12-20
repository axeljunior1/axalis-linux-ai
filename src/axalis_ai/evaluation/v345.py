"""Comparaison hors ligne des poids retenus et des références."""
import json
import torch
from .v342 import measure
from ..training.v342 import expected
from ..training.v344 import model as last
from ..training.v345 import (REPORT, LOCK, ROOT, sha, reference, model, restore,
                             fetch, previous, read, historical, WEIGHTS, rank)
from ..data.v342 import create
from ..inference.guard343 import resolve
from ..training.v34 import DIALOGUE


def probe():
    rows = []
    for j,line in enumerate((ROOT/"data/test-v345.txt").read_text(encoding="utf8").splitlines()):
        key,template = line.split("|")
        for i in range(5):
            r = create(key,template,2,i,folder="prairie")
            r.pop("case")
            r["id"] = f"probe-{j}-{i}"
            rows.append(r)
    return rows


def pairs(data,lines):
    hits = [expected(r)==s for r,s in zip(data,lines,strict=True) if r["kind"]=="command"]
    if len(hits)!=70:
        raise ValueError("Paires incomplètes")
    return [sum(a and b for a,b in zip(hits[j:j+5],hits[j+5:j+10])) for j in range(0,70,10)]


def selected():
    report = json.loads(REPORT.read_bytes())
    locks = json.loads(LOCK.read_bytes())
    if report["corpus"]!=sha(LOCK) or [r["weight"] for r in report["runs"]]!=list(WEIGHTS):
        raise ValueError("Expérience incomplète")
    for k,h in locks.items():
        path = ROOT/("data/test-v345.txt" if k=="probe" else f"reports/corpus-{k}.json")
        if sha(path)!=h:
            raise ValueError(k)
    chosen = max(report["runs"],key=lambda r:rank(r["scores"]))["weight"]
    if chosen!=report["chosen"]:
        raise ValueError("Sélection différente")
    return chosen


def main():
    torch.set_num_threads(2)
    weight = selected()
    models = {"v343":reference(19),"v344":last(19),"v345":model(weight)}
    old = restore(19,"adapt341")
    sets = {"probe":probe(),"v344":fetch("test"),"v343":previous("test"),
            "v342":read("test"),"v34":historical("test")}
    results = {}
    for name,data in sets.items():
        qs = [r["instruction"] for r in data]
        segments = [s for _,s in old.predict(qs)]
        results[name] = {}
        for engine,net in models.items():
            current = net.predict(qs,segments)
            plain = [line for line,_ in current]
            assisted = [resolve(q,k,s,net.patterns) for q,(_,k),s in zip(qs,current,segments,strict=True)]
            for suffix,lines in (("",plain),("_assisted",assisted)):
                stats = measure(data,lines)
                stats["false_declines"] = sum(r["kind"]=="command" and line==DIALOGUE["decline"]
                                              for r,line in zip(data,lines,strict=True))
                if name=="probe":
                    stats["pair_hits"] = pairs(data,lines)
                results[name][engine+suffix] = stats
                print(name,engine+suffix,*(stats["correct"][k] for k in ("command","clarify","decline","wrong")),
                      sum(stats.get("pair_hits",[])))
    (ROOT/"reports/test-v345.json").write_text(json.dumps(dict(
        weight=weight,corpus=sha(LOCK),results=results),
        ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
