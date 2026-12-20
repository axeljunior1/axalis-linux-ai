"""Comparaison à règles constantes, avec et sans assistance."""
import json
import torch
from ..training.v34 import DIALOGUE
from .v342 import measure, old_rows
from ..training.v343 import model as baseline
from ..training.v344 import REPORT, ROOT, sha, LOCK, restore, read, model, fetch, previous, SEEDS
from ..inference.guard343 import resolve


def main():
    report = json.loads(REPORT.read_bytes())
    if report["corpus"] != sha(LOCK) or [r["seed"] for r in report["runs"]] != list(SEEDS):
        raise ValueError("Sélection incomplète")
    torch.set_num_threads(2)
    models = {"v343":baseline(19),"v344":model(report["chosen"])}
    old = restore(19,"adapt341")
    sets = {"v344":fetch("test"),"v343":previous("test"),"v342":read("test"),"v34":old_rows("test")}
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
                stats["false_declines"] = sum(r["kind"]=="command" and l==DIALOGUE["decline"]
                                              for r,l in zip(data,lines,strict=True))
                results[name][engine+suffix] = stats
                print(name,engine+suffix,*(stats["correct"][k] for k in ("command","clarify","decline","wrong")))
    (ROOT/"reports/test-v344.json").write_text(json.dumps(dict(
        seed=report["chosen"],corpus=sha(LOCK),results=results),
        ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
