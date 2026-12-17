"""Comparaison figée V3.2/V3.3, aucun apprentissage sur les réserves."""
import json
import torch
from .calibrate_v33 import evaluate
from .v31 import fresh
from .v32 import held
from ..training.v3 import rows, ROOT, sha
from ..data.v25.build import norm
from ..inference import selective
from ..training.v32 import additions, augment

RESERVE = ROOT/"data/reserve-v33.txt"


CONFIRM = ROOT/"data/confirmation-v33.txt"


def questions(path=RESERVE):
    data = []
    for line in path.read_text(encoding="utf8").splitlines():
        kind,cmd,text = line.split("|")
        data.append(dict(kind=kind,command=cmd,instruction=text))
    train = rows("train")
    known = {norm(r["instruction"]) for lot in (train,augment(train),additions(),rows("validation"),
             rows("test"),fresh(),held()) for r in lot}
    if path==CONFIRM:
        known.update(norm(r["instruction"]) for r in questions())
    if len({norm(r["instruction"]) for r in data}-known)!=(24 if path==CONFIRM else 48):
        raise ValueError("Questions répétées")
    return data


def main():
    torch.set_num_threads(2)
    model,version = selective.load()
    if version!="3.3":
        raise ValueError("Relancer calibrate_v33 sur les poids locaux")
    report = dict(confirmation=sha(CONFIRM),reserve=sha(RESERVE),config=sha(selective.CONFIG),sets={})
    for name,data in (("confirmation",questions(CONFIRM)),("fresh",questions()),("previous",rows("test")),("v31",list(fresh())),("v32",list(held()))):
        before = evaluate(data,model.model.predict)
        after = evaluate(data,model.predict)
        lost = {r["question"] for r in after["mistakes"]}-{r["question"] for r in before["mistakes"]}
        result = dict(before=before["counts"],after=after["counts"],lost=sorted(lost))
        if name in ("fresh","confirmation"):
            result["errors"] = after["mistakes"]
        report["sets"][name] = result
        print(name,before["counts"],after["counts"],len(lost))
    (ROOT/"reports/comparison-v33.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
