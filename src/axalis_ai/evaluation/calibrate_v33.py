"""Réglage sur validation uniquement et mesures du coût des abstentions."""
import json
from collections import Counter
import torch
from ..inference import context
from ..inference.selective import Selective, decide, CONFIG, digest
from ..training.v3 import rows


def evaluate(data,predict):
    counts = Counter()
    mistakes = []
    for r in data:
        kind,key,text = predict(r["instruction"])
        expected = r.get("kind","command")
        if expected=="command":
            expected = "answer"
        counts[expected] += 1
        ok = kind==expected
        if expected=="answer":
            ok = ok and text.split("\n")[0]==r["command"]
            if kind!="answer":
                counts["blocked"] += 1
        if kind=="answer":
            counts["proposed"] += 1
            if not ok:
                counts["wrong_command"] += 1
        if ok:
            counts[expected+"_ok"] += 1
        else:
            mistakes.append(dict(question=r["instruction"],expected=expected,actual=kind,label=key))
    return dict(counts=counts,mistakes=mistakes)


def calibrate():
    torch.set_num_threads(2)
    model = context.load()
    gate = Selective(model,0)
    val = rows("validation")
    cache = {r["instruction"]:gate.candidate(r["instruction"]) for r in val}
    baseline = evaluate(val,model.predict)["counts"]
    trials = []
    for i in range(0,100,5):
        threshold = i/100
        counts = evaluate(val,lambda q:decide(*cache[q],threshold))["counts"]
        trials.append(dict(threshold=threshold,correct=counts["answer_ok"],wrong=counts["wrong_command"]))
    # Perdre au plus deux bonnes commandes par rapport au filtrage seul.
    valid = [t for t in trials if t["correct"]>=trials[0]["correct"]-2]
    selected = min(valid,key=lambda t:(t["wrong"],-t["correct"],t["threshold"]))
    result = dict(weights=digest(),threshold=selected["threshold"],baseline=baseline,trials=trials)
    CONFIG.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(baseline,trials[0],selected)
    for r in val:
        q = r["instruction"]
        if "command" in r and model.predict(q)[2].split("\n")[0]==r["command"] and cache[q][0][0]!="answer":
            print("Perte",q,cache[q][0][1])


if __name__=="__main__":
    calibrate()
