"""Trois entraînements, validation antérieure et test V3.4.4 réservé."""
import json
import torch
from .v343 import fit, trained, restore, SEEDS, ROOT, sha, load, read, fetch as previous
from ..data.v344 import LOCK, fetch

REPORT = ROOT/"reports/train-v344.json"


def model(seed):
    return trained("focus",seed,version="v344",lock=LOCK)


def main():
    torch.set_num_threads(2)
    val = previous("validation")
    if json.loads(LOCK.read_bytes())["validation"] != sha(ROOT/"data/processed/v343/validation.jsonl"):
        raise ValueError("Validation différente")
    old = restore(19,"adapt341")
    segments = [s for _,s in old.predict([r["instruction"] for r in val])]
    base = load("train")
    train = base+[r for r in base if not r.get("args")]*3+(read("extra")+previous("extra")+fetch("extra"))*8
    runs = [fit(s,"focus",train,val,segments,version="v344",lock=LOCK) for s in SEEDS]
    chosen = sorted(runs,key=lambda r:r["best"])[1]["seed"]
    report = dict(corpus=sha(LOCK),samples=len(train),runs=runs,chosen=chosen)
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
