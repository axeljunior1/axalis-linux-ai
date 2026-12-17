"""Comparaison après sélection, sur les mêmes questions et les mêmes chemins."""
import json
import shlex
import statistics
import time
from collections import Counter
import torch
from ..training.v342 import REPORT, ROOT, sha, LOCK, restore, trained, read, expected, label
from ..training.v34 import DIALOGUE
from ..data.v341 import load
from ..data.v342 import PAIRS
from ..data.v34 import read as old_rows
from ..inference import selective
from ..inference.guard342 import filter_line


def measure(data,lines):
    counts,totals = Counter(),Counter()
    by_intent,paired,errors = Counter(),{},[]
    for row,line in zip(data,lines,strict=True):
        kind = row["kind"]
        ok = line==expected(row)
        counts[kind] += int(ok)
        totals[kind] += 1
        if line not in DIALOGUE.values() and line:
            totals["proposed"] += 1
            counts["wrong"] += int(not ok)
        if kind=="command":
            key = row["intent"]
            by_intent[key] += int(ok)
            if "case" in row:
                paired[key,row["case"]] = ok
            try:
                words = shlex.split(line)
            except ValueError:
                words = []
            for k,v in row["args"].items():
                totals[k] += 1
                counts[k] += int(str(v) in words)
            if "p" in row["args"]:
                totals["variable"] += 1
                counts["variable"] += int(ok)
        if not ok and len(errors)<6:
            errors.append(dict(q=row["instruction"],expected=expected(row),output=line))
    pairs = {}
    if paired:
        for keys in PAIRS:
            pairs["/".join(keys)] = sum(all(paired[k,i] for k in keys) for i in range(10))
    return dict(correct=counts,total=totals,by_intent=by_intent,groups=pairs,errors=errors)


def compare(data,net,old,assistant=None):
    questions = [r["instruction"] for r in data]
    previous = old.predict(questions)
    current = net.predict(questions,[s for _,s in previous])
    results = dict(v341=measure(data,[line for line,_ in previous]),
                   v342=measure(data,[line for line,_ in current]))
    results["filtered"] = measure(data,[filter_line(q,line) for q,(line,_) in zip(questions,current)])
    results["v342"]["intent_hits"] = sum(key==label(r) for (_,key),r in zip(current,data))
    if assistant:
        lines = []
        for q in questions:
            kind,_,text = assistant.predict(q)
            lines.append(DIALOGUE.get(kind,text.partition("\n")[0]))
        results["assistant"] = measure(data,lines)
    return results


def main():
    report = json.loads(REPORT.read_bytes())
    if report["corpus"]!=sha(LOCK) or len(report["runs"])!=6:
        raise ValueError("Sélection incomplète")
    torch.set_num_threads(2)
    net = trained(**report["chosen"])
    old = restore(19,"adapt341")
    assistant,version = selective.load()
    result = dict(training=sha(REPORT),chosen=report["chosen"],assistant_version=version)
    times = []
    for r in read("validation")[::4]:
        q = [r["instruction"]]
        start = time.perf_counter()
        net.predict(q,[old.predict(q)[0][1]])
        times.append(1000*(time.perf_counter()-start))
    result.update(median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))])
    for key,data in (("test",read("test")),("previous",load("test")),("broad",old_rows("test"))):
        result[key] = compare(data,net,old,assistant)
        for engine,stats in result[key].items():
            print(key,engine,dict(stats["correct"]),stats["groups"])
            if engine!="v342" or key!="test":
                for field in ("by_intent","errors"):
                    del stats[field]
    (ROOT/"reports/test-v342.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
