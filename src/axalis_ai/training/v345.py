"""Comparer la répétition des ajouts V3.4.4 à graine fixe."""
import json
import torch
from .v342 import fit, trained, restore, read, load, ROOT, sha, expected
from .v343 import model as reference
from ..data.v343 import fetch as previous
from ..data.v344 import fetch
from ..data.v34 import read as historical, norm

LOCK = ROOT/"reports/corpus-v345.json"
REPORT = ROOT/"reports/train-v345.json"
WEIGHTS = (1,3,8)


def model(weight):
    return trained(f"w{weight}",19,version="v345",lock=LOCK)


def rank(scores):
    return sum(scores.values()), min(scores.values())


def main():
    torch.set_num_threads(2)
    sets = {"v34":historical("validation"),"v342":read("validation"),"v343":previous("validation")}
    val = sum(sets.values(),[])
    base = load("train")
    common = base+[r for r in base if not r.get("args")]*3+(read("extra")+previous("extra"))*8
    extra = fetch("extra")
    known = {norm(r["instruction"]) for r in common+extra}
    if any(norm(r["instruction"]) in known for r in val):
        raise ValueError("Validation contaminée")
    hashes = {v:sha(ROOT/f"reports/corpus-{v}.json") for v in ("v34","v341","v342","v343","v344")}
    hashes["probe"] = sha(ROOT/"data/test-v345.txt")
    LOCK.write_text(json.dumps(hashes,indent=2)+"\n",encoding="utf8")
    questions = [r["instruction"] for r in val]
    segments = [s for _,s in restore(19,"adapt341").predict(questions)]

    def scores(net):
        lines = iter(net.predict(questions,segments))
        return {k:sum(next(lines)[0]==expected(r) for r in rows) for k,rows in sets.items()}

    runs = []
    baseline = scores(reference(19))
    for w in WEIGHTS:
        train = common+extra*w
        run = fit(19,f"w{w}",train,val,segments,version="v345",lock=LOCK)
        run.update(weight=w,samples=len(train),scores=scores(model(w)))
        runs.append(run)
    best = max(runs,key=lambda r:rank(r["scores"]))
    report = dict(corpus=sha(LOCK),sizes={k:len(v) for k,v in sets.items()},
                  baseline=baseline,runs=runs,chosen=best["weight"])
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(baseline,[(r["weight"],r["scores"]) for r in runs])


if __name__=="__main__":
    main()
