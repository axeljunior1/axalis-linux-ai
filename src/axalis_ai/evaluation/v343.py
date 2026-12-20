"""Comparaison des réseaux et des règles sur les mêmes questions."""
import json
import sys
import torch
from .v342 import measure, old_rows, filter_line
from ..training.v343 import REPORT, ROOT, sha, LOCK, restore, trained, read, model, fetch
from ..inference.guard343 import resolve


def main():
    report = json.loads(REPORT.read_bytes())
    if report["corpus"] != sha(LOCK) or len(report["runs"]) != 3:
        raise ValueError("Sélection incomplète")
    torch.set_num_threads(2)
    net = model(report["chosen"])
    base = trained("contrast",19)
    old = restore(19,"adapt341")
    validation = "--validation" in sys.argv
    sets = {"validation":fetch("validation")} if validation else {
        "v343":fetch("test"), "v342":read("test"), "v34":old_rows("test")}
    results = {}
    for name,data in sets.items():
        qs = [r["instruction"] for r in data]
        segments = [s for _,s in old.predict(qs)]
        before = base.predict(qs,segments)
        current = net.predict(qs,segments)
        results[name] = {}
        for engine,lines in {
            "v342":[line for line,_ in before],
            "filtered342":[filter_line(q,line) for q,(line,_) in zip(qs,before)],
            "neural":[line for line,_ in current],
            "assisted":[resolve(q,k,s,net.patterns) for q,(_,k),s in zip(qs,current,segments)]
        }.items():
            stats = measure(data,lines)
            results[name][engine] = stats
            print(name,engine,dict(stats["correct"]),dict(stats["total"]))
            if validation and engine=="assisted":
                print(stats["errors"])
    if not validation:
        (ROOT/"reports/test-v343.json").write_text(json.dumps(dict(
            seed=report["chosen"],corpus=sha(LOCK),results=results),
            ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
