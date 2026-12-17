"""Comparaison à décodage libre. Aucun texte généré n'est exécuté."""
import json
import time
from collections import Counter
import torch
from ..training.v3 import rows, ROOT, CK, REPORT, sha, tokenizer
from ..training.v2 import restore
from ..inference.hybrid import ASK, DECLINE
from ..inference.dialogue import Dialogue

SUMMARY = ROOT/"reports/comparison-v3.json"


def choose():
    scores = {}
    for profile in ("micro","v1"):
        stats = json.loads((ROOT/f"reports/v3-{profile}.json").read_bytes())
        if len(stats["epochs"]) != 4 or stats["corpus"] != sha(REPORT):
            raise ValueError("Entraînement incomplet")
        scores[profile] = stats["epochs"][stats["selected_epoch"]-1]["validation_loss"]
    return min(scores,key=scores.get)


def measure(data, predict, known):
    hits, totals = Counter(), Counter()
    start = time.perf_counter()
    for row in data:
        text = predict(row["instruction"])
        kind = row["kind"]
        if kind=="command":
            key = "variable" if row["args"] else "fixed"
            totals[key] += 1
            line = text.partition("\n")[0]
            ok = line == row["command"]
            if key=="variable":
                for metric,hit in (
                    ("utility",line.split()[:1]==row["command"].split()[:1]),
                    ("literal_path",row["args"]["p"] in line)):
                    totals[metric] += 1
                    hits[metric] += int(hit)
            if row.get("typo"):
                totals["typo"] += 1
                hits["typo"] += int(ok)
            hits[key] += int(ok)
            hits[kind] += int(ok)
        else:
            hits[kind] += int(text in known[kind])
        totals[kind] += 1
        hits["full"] += int(text==row["response"])
        totals["full"] += 1
    return dict(correct=hits,total=totals,ms_per_request=1000*(time.perf_counter()-start)/len(data))


def main():
    torch.set_num_threads(2)
    selected = choose()
    data = rows("test")
    tok = tokenizer()
    results = dict(selected=selected,corpus=sha(REPORT),scores={})
    hybrid = Dialogue(torch.load(CK/"v2-hybrid.pt",map_location="cpu",weights_only=True))
    known = {"clarify":set(ASK.values()),"decline":{DECLINE}}
    for r in rows("train"):
        if r["kind"] in known:
            known[r["kind"]].add(r["response"])
    results["scores"]["hybrid"] = measure(data,lambda q:hybrid.predict(q)[2],known)
    for name in ("v2-v1-73","v3-micro","v3-v1"):
        model = restore(CK/(name+".pt"))
        def predict(q):
            return tok.decode(model.generate(tok.prompt(q),80),errors="replace")
        results["scores"][name] = measure(data,predict,known)
        print(name,results["scores"][name],flush=True)
    SUMMARY.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
