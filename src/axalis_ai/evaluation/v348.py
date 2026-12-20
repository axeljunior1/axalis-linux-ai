"""Comparaison des variantes figées. Les prédictions restent du texte."""
import json
import sys
import torch
from .v346 import measure
from ..inference.v348 import Assistant
from ..data.v348 import (ROOT, cases, LOCK, signatures, sha, pairs, rows, probe,
                         historical, read, previous, fetch)


def main():
    if signatures()!=json.loads(LOCK.read_bytes()):
        raise ValueError("Corpus différent")
    torch.set_num_threads(2)
    engine = Assistant()
    validation = "--validation" in sys.argv
    sets = {"validation":pairs("validation"),
            "old_val":historical("validation")+read("validation")+previous("validation")} if validation else {
        "v348":cases(),"v347":pairs("test"),"v346":rows("test"),"v345":probe(),
        "history":historical("test")+read("test")+previous("test")+fetch("test")}
    results = {}
    for name,data in sets.items():
        qs = [r["instruction"] for r in data]
        variants = engine.variants(qs)
        results[name] = {}
        for variant,lines in zip(("v347","split","assisted"),variants,strict=True):
            stats = measure(data,lines,name in ("validation","v348","v347","v346"))
            stats["changed"] = sum(a!=b for a,b in zip(variants[0],lines,strict=True))
            results[name][variant] = stats
            print(name,variant,*(stats.get(k,"-") for k in ("command","decline","clarify","mixed",
                  "command_on_decline","false_decline","changed")))
        if validation:
            from ..training.v342 import expected
            print([(r["instruction"],expected(r),line) for r,line,old in zip(data,variants[-1],variants[0])
                   if expected(r)!=line and line!=old][:3])
    if not validation:
        (ROOT/"reports/test-v348.json").write_text(json.dumps(dict(
            corpus=sha(LOCK),results=results),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
