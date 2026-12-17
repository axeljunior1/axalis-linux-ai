"""Comparaison figée V2 et V2.1, aucune commande n'est exécutée."""
import json
from time import perf_counter
from collections import Counter
import torch
from ..inference.dialogue import Dialogue
from .performance import get_model, ROOT, sha, read_lines
from .protocol import normalize, references
from ..training.v2 import CARDS
from ..data.v2 import generate

BASE = ROOT/"data/v21"
EXPECTED = dict(user="whoami",memory="free -h",uptime="uptime -p",hostname="hostname",
                date="date",kernel_release="uname -r",devices="lsblk",processes="ps -ef")


def questions():
    locked=json.loads((BASE/"lock.json").read_text(encoding="utf-8"))
    for name,digest in locked.items():
        if sha((BASE/name).read_text(encoding="utf-8").encode())!=digest:
            raise ValueError("Jeu modifié")
    items=read_lines(BASE/"final.jsonl")
    assert Counter(r["kind"] for r in items)==dict(rephrase=60, context=60, clarify=30, decline=30)
    for line in (BASE/"extension.txt").read_text(encoding="utf-8").splitlines():
        task,*texts=line.split("|")
        for i,q in enumerate(texts):
            items.append(dict(intent=task,id=f"{task}-{i}",instruction=q,kind="extension"))
    prompts={normalize(r["instruction"]) for r in items}
    assert len(prompts)==len(items)==220
    assert not prompts.intersection(normalize(r["instruction"]) for r in generate())
    return items


def score(model,items):
    hits,totals=Counter(),Counter()
    errors=[]
    times=[]
    for _ in range(5):
        model.predict("Dans quel dossier suis-je ?")
    for item in items:
        start=perf_counter()
        action,label,text=model.predict(item["instruction"])
        times.append((perf_counter()-start)*1000)
        kind=item["kind"]
        groups=[kind]
        if kind=="extension":
            ok=action=="answer" and text.splitlines()[0]==EXPECTED[item["intent"]]
        elif kind in ("clarify","decline"):
            ok=action==kind and label==item["reason"]
        else:
            groups.extend(("clear",item["intent"]))
            if item["typo"]:
                groups.append("typo")
            choices=references(CARDS[item["intent"]],item["args"])
            ok=action=="answer" and text.splitlines()[0] in choices
        for g in groups:
            hits[g]+=int(ok)
            totals[g]+=1
        if not ok:
            errors.append(dict(id=item["id"],expected=item.get("intent",item.get("reason")),
                               actual=label,response=text))
    return dict(counts={g:[hits[g],n] for g,n in totals.items()},errors=errors,
                p95_ms=sorted(times)[(95*len(times)-1)//100],max_ms=max(times))


if __name__=="__main__":
    path=ROOT/"reports/v21.json"
    if path.exists():
        raise FileExistsError("Résultats déjà enregistrés")
    torch.set_num_threads(2)
    items=questions()
    old=get_model()
    results={"v2":score(old,items),"v21":score(Dialogue(old.state),items)}
    with path.open("x",encoding="utf-8") as f:
        json.dump(results,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for name,res in results.items():
        print(name,res["counts"],res["p95_ms"],res["max_ms"])
    print([(e["id"],e["expected"],e["actual"]) for e in results["v21"]["errors"]])
