"""Comparer la référence avec ou sans veto, à prédictions de lecture constantes."""
import json
import torch
from .v346 import measure, probe, restore, reference, model, fetch, resolve
from ..training.v347 import (ROOT, LOCK, pairs, rows, historical,
                             previous, read, sha)
from ..model.detector347 import combine
from ..inference.v347 import detectors


def compare(data,old,base,prior,nets,paired=False):
    qs = [r["instruction"] for r in data]
    seg = [s for _,s in old.predict(qs)]
    pred = base.predict(qs,seg)
    lines = [line for line,_ in pred]
    assisted = [resolve(q,k,s,base.patterns) for q,(_,k),s in zip(qs,pred,seg,strict=True)]
    results = {"v343":measure(data,lines,paired),"v343_rules":measure(data,assisted,paired),
               "v346":measure(data,[line for line,_ in prior.predict(qs,seg)],paired)}
    for seed,(net,t) in nets.items():
        scores = net.scores(qs)
        final = combine(lines,scores,t)
        stats = measure(data,final,paired)
        stats["blocked"] = sum(p>=t for p in scores)
        stats["new_refusals"] = sum(a!=b for a,b in zip(lines,final))
        stats["blocked_commands"] = sum(p>=t and r["kind"]=="command" for p,r in zip(scores,data))
        results[f"v347-{seed}"] = stats
    return results


def main():
    torch.set_num_threads(2)
    chosen,nets = detectors()
    old = restore(19,"adapt341")
    base,prior = reference(19),model(19)
    sets = {"v347":pairs("test"),"v346":rows("test"),"v345":probe(),
            "history":historical("test")+read("test")+previous("test")+fetch("test")}
    results = {}
    for k,data in sets.items():
        results[k] = compare(data,old,base,prior,nets,k in ("v347","v346"))
        for name,r in results[k].items():
            print(k,name,*(r.get(field,"-") for field in ("command","decline","clarify","mixed",
                  "command_on_decline","false_decline","blocked","blocked_commands")))
    report = dict(corpus=sha(LOCK),chosen=chosen,results=results)
    (ROOT/"reports/test-v347.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
