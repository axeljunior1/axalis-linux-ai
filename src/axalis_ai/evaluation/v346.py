"""Tests à règles constantes, avec mesures par paire et par initialisation."""
import json
from collections import Counter
import torch
from .v345 import probe, selected, model as v345, reference, resolve, expected, DIALOGUE
from ..training.v346 import (ROOT, REPORT, LOCK, sha, SEEDS, check, rows, model,
                             restore, historical, read, previous, fetch)


def measure(data,lines,paired=False):
    counts = Counter()
    hits = []
    for row,line in zip(data,lines,strict=True):
        kind = row["kind"]
        ok = line==expected(row)
        counts[kind] += int(ok)
        counts["total_"+kind] += 1
        counts["wrong_command"] += int(not ok and line not in DIALOGUE.values())
        counts["command_on_decline"] += int(kind=="decline" and line not in DIALOGUE.values())
        counts["false_decline"] += int(kind=="command" and line==DIALOGUE["decline"])
        hits.append(ok)
    if paired:
        if len(data)%2:
            raise ValueError("Paire incomplète")
        for i in range(0,len(data),2):
            a,b = data[i:i+2]
            group = "mixed" if "decline" in (a["kind"],b["kind"]) else "contrast"
            counts[group] += int(hits[i] and hits[i+1])
            counts["total_"+group] += 1
    return dict(counts)


def engines():
    check()
    report = json.loads(REPORT.read_bytes())
    runs = report["runs"]
    if report["corpus"]!=sha(LOCK) or [r["seed"] for r in runs]!=list(SEEDS):
        raise ValueError("Entraînements incomplets")
    chosen = sorted(runs,key=lambda r:r["best"])[1]["seed"]
    if chosen!=report["chosen"]:
        raise ValueError("Sélection différente")
    nets = {"v343":reference(19),"v345":v345(selected())}
    nets.update({f"v346-{s}":model(s) for s in SEEDS})
    return chosen,nets


def compare(data,nets,old,paired=False):
    questions = [r["instruction"] for r in data]
    segments = [s for _,s in old.predict(questions)]
    results = {}
    for name,net in nets.items():
        predictions = net.predict(questions,segments)
        lines = [line for line,_ in predictions]
        assisted = [resolve(q,k,s,net.patterns) for q,(_,k),s in zip(questions,predictions,segments,strict=True)]
        results[name] = measure(data,lines,paired)
        results[name+"_assisted"] = measure(data,assisted,paired)
    return results


def main():
    torch.set_num_threads(2)
    chosen,nets = engines()
    old = restore(19,"adapt341")
    sets = {"v346":rows("test"),"v345":probe(),"v344":fetch("test"),
            "v343":previous("test"),"v342":read("test"),"v34":historical("test")}
    results = {k:compare(v,nets,old,k=="v346") for k,v in sets.items()}
    totals = {name:{metric:sum(results[k][name][metric] for k in ("v34","v342","v343","v344"))
                     for metric in results["v34"][name]}
              for name in results["v346"]}
    print("Selected",chosen)
    for name,stats in totals.items():
        print(name,[(d.get("command",0),d.get("clarify",0),d.get("decline",0),
                     d.get("command_on_decline",0),d.get("false_decline",0),
                     d.get("contrast"),d.get("mixed"))
                    for d in (stats,results["v345"][name],results["v346"][name])])
    (ROOT/"reports/test-v346.json").write_text(json.dumps(dict(
        corpus=sha(LOCK),chosen=chosen,historical=totals,results=results),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
