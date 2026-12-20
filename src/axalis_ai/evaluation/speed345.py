"""Temps de classement seul, après échauffement."""
import json
import random
from statistics import median
from time import perf_counter_ns
import torch
from .v345 import selected, model, probe, fetch, previous, read, historical, ROOT
from ..inference.compact345 import Compact


def main():
    torch.set_num_threads(1)
    net = model(selected())
    fast = Compact(net)
    rows = probe()+fetch("test")+previous("test")+read("test")+historical("test")
    qs = [r["instruction"] for r in rows]
    random.Random(19).shuffle(qs)
    fns = [lambda q:net.classify([q])[0],fast.predict_one]
    for f in fns:
        for q in qs[:30]:
            f(q)
    times = [[],[]]
    differences = 0
    for i,q in enumerate(qs):
        predictions = []
        for j in (i%2,1-i%2):
            start = perf_counter_ns()
            predictions.append(fns[j](q))
            times[j].append((perf_counter_ns()-start)/1000)
        differences += predictions[0]!=predictions[1]
    result = dict(questions=len(qs),differences=differences)
    for name,elapsed in zip(("torch","compact"),times):
        result[name] = dict(median_us=median(elapsed),p95_us=sorted(elapsed)[int(.95*len(qs))])
    print(result)
    (ROOT/"reports/speed-v345.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
