"""Trois initialisations, sélection médiane sur validation historique."""
import json
import torch
from .v342 import fit, trained, restore, SEEDS
from ..data.v346 import (ROOT, LOCK, sha, signatures, rows, historical, load,
                          read, previous, fetch)

REPORT = ROOT/"reports/train-v346.json"


def model(seed):
    return trained("pairs",seed,version="v346",lock=LOCK)


def check():
    if json.loads(LOCK.read_bytes())!=signatures():
        raise ValueError("Corpus différent")


def main():
    check()
    torch.set_num_threads(2)
    val = historical("validation")+read("validation")+previous("validation")
    old = restore(19,"adapt341")
    segments = [s for _,s in old.predict([r["instruction"] for r in val])]
    base = load("train")
    train = base+[r for r in base if not r.get("args")]*3
    train += (read("extra")+previous("extra"))*8+(fetch("extra")+rows("extra"))*3
    runs = [fit(s,"pairs",train,val,segments,version="v346",lock=LOCK) for s in SEEDS]
    chosen = sorted(runs,key=lambda r:r["best"])[1]["seed"]
    report = dict(corpus=sha(LOCK),samples=len(train),runs=runs,chosen=chosen)
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
