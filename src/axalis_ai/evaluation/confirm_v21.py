"""Confirmation V2.1 sur le second lot réservé après la première évaluation."""
import json
import torch
from .v21 import BASE, ROOT, Dialogue, get_model, read_lines, score, questions, sha, normalize, generate

if __name__=="__main__":
    path=ROOT/"reports/confirmation-v21.json"
    if path.exists():
        raise FileExistsError("Lot de confirmation déjà ouvert")
    f=BASE/"confirmation.jsonl"
    rows=read_lines(f)
    prompts={normalize(r["instruction"]) for r in rows}
    previous=questions()
    assert len(prompts)==len(rows)==116
    assert not prompts.intersection(normalize(r["instruction"]) for r in [*previous,*generate()])
    for r in rows:
        if r["kind"]=="clear":
            r["kind"]="confirmation"
            r["typo"]=False
        if r["kind"] in ("clarify","decline"):
            r["reason"]=r["label"]
        else:
            r["intent"]=r["label"]
    torch.set_num_threads(2)
    old=get_model()
    new=Dialogue(old.state)
    results=dict(questions=sha(f.read_text(encoding="utf-8").encode()),
                 engine=sha((ROOT/"src/axalis_ai/inference/dialogue.py").read_text(encoding="utf-8").encode()),
                 v2=score(old,rows),v21=score(new,rows),regression=score(new,previous)["counts"])
    with path.open("x",encoding="utf-8") as out:
        json.dump(results,out,indent=2,ensure_ascii=False)
        out.write("\n")
    for model in ["v2","v21"]:
        print(model,results[model]["counts"],results[model]["p95_ms"],results[model]["max_ms"])
    print(results["v21"]["errors"])
