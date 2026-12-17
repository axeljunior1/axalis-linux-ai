"""Test après sélection. Comparaison sur questions identiques, sans exécution."""
import json
import shlex
import statistics
import time
from collections import Counter
import torch
from ..training.v341 import restore, REPORT, ROOT, sha, LOCK, load
from ..inference import selective
from . import v34
from ..training.adapt341 import RESULT


def classify(data,results):
    counts = Counter()
    mistakes = []
    for row,(line,spans) in zip(data,results,strict=True):
        expected = row["args"]
        counts["command"] += int(line==row["command"])
        counts["utility"] += int(line.split()[:1]==row["command"].split()[:1])
        try:
            words = shlex.split(line)
        except ValueError:
            counts["bad_quotes"] += 1
            words = []
        for k,value in expected.items():
            counts[k] += int(str(value) in words)
            if spans is not None:
                counts["span_"+k] += int(spans.get(k)==str(value))
        if line!=row["command"] and len(mistakes)<5:
            mistakes.append(dict(question=row["instruction"],expected=row["command"],line=line))
    return dict(counts=counts,errors=mistakes)


def main():
    report = json.loads(REPORT.read_bytes())
    if report["corpus"]!=sha(LOCK) or len(report["runs"])!=3:
        raise ValueError("Sélection incomplète")
    torch.set_num_threads(2)
    adapt = json.loads(RESULT.read_bytes())
    if adapt["parent"]!=sha(REPORT):
        raise ValueError("Mesures périmées")
    def avg(r):
        return tuple(sum(run["best"][i] for run in r["runs"]) for i in range(2))
    prefix = "v341"
    if avg(adapt)>avg(report):
        prefix,report = "adapt341",adapt
    net = restore(report["chosen"],prefix)
    val = load("validation")
    summary = {}
    for i,k in enumerate(("command","span_p")):
        values = [r["best"][i] for r in report["runs"]]
        summary[k] = dict(mean=statistics.mean(values),sd=statistics.stdev(values))
    times = []
    for r in val[:60]:
        start = time.perf_counter()
        net.predict([r["instruction"]])
        times.append(1000*(time.perf_counter()-start))
    result = dict(prefix=prefix,adapt=sha(RESULT),training=sha(REPORT),chosen=report["chosen"],validation=summary,
                  p95_ms=sorted(times)[56],median_ms=statistics.median(times))
    baseline = v34.restore("copy",19,20000)
    tok = v34.tokenizer()
    assistant,version = selective.load()
    data = load("test")
    questions = [r["instruction"] for r in data]
    outputs = net.predict(questions)
    result["segments"] = classify(data,outputs)
    result["examples"] = [dict(question=q,generated=line,expected=r["command"]) for q,(line,_),r in zip(questions,outputs,data)][::17]
    result["assistant-"+version] = classify(data,[(assistant.predict(q)[2].split("\n")[0],None) for q in questions])
    predictions = []
    for i in range(0,len(data),48):
        prompt = [tok.prompt(q) for q in questions[i:i+48]]
        predictions.extend((tok.decode(ids,errors="replace").partition("\n")[0],None)
                           for ids in v34.generate(baseline,prompt,128))
    result["token_copy"] = classify(data,predictions)
    by_intent = {}
    for key in sorted({r["intent"] for r in data}):
        pairs = [(r,p) for r,p in zip(data,outputs) if r["intent"]==key]
        by_intent[key] = classify(*zip(*pairs))["counts"]
    result["intents"] = by_intent
    # Régression sur l'ancien lot, y compris les intentions sans argument.
    old = v34.read("test")
    lines = [text for text,_ in net.predict([r["instruction"] for r in old])]
    result["previous"] = v34.scores(old,lines)["counts"]
    for k,v in result.items():
        if k!="intents":
            print(k,v.get("counts",v) if isinstance(v,dict) else v)
    (ROOT/"reports/test-v341.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
