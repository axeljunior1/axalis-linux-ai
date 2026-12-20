"""Paires lecture et modification, avec contrôles sans exécution des prédictions."""
import json
from .v346 import ROOT, create, sha, verify, rows, shapes, load, read, previous, fetch, historical
from ..training.v346 import check
from ..training.v342 import CK
from ..evaluation.v345 import probe

LOCK = ROOT/"reports/corpus-v347.json"
FOLDERS = {"extra":"falaise","validation":"pinède","test":"dune"}


def pairs(part):
    lines = (ROOT/f"data/{part}-v347.txt").read_text(encoding="utf8").splitlines()
    data = []
    for j,line in enumerate(lines):
        intent,left,right = line.split("|")
        for i in range(5):
            for side,(key,text) in enumerate(((intent,left),("decline",right))):
                row = create(key,text,2,i,folder=FOLDERS[part])
                row.pop("case")
                row["id"] = f"{part}-{j}-{i}-{side}"
                data.append(row)
    return data


def fingerprints():
    check()
    files = [ROOT/f"data/{p}-v347.txt" for p in FOLDERS]
    files += [ROOT/"reports/corpus-v346.json",ROOT/"data/test-v345.txt",
              CK/"v343-focus-19.pt",CK/"adapt341-19.pt"]
    return {f.name:sha(f) for f in files}


def main():
    known = load("train")+probe()+rows("test")+rows("extra")+fetch("extra")+fetch("test")
    for get in (historical,read,previous):
        known += get("validation")+get("test")
    seen = shapes(known+read("extra")+previous("extra"))
    cases = []
    for part,folder in FOLDERS.items():
        data = pairs(part)
        masked = shapes(data)
        if masked & seen or len(masked)*5!=len(data):
            raise ValueError(part,masked & seen)
        seen.update(masked)
        cases.extend(data)
        cases.extend(create("grep","Recherche {q} dans {p}",2,i,folder=folder) for i in range(5))
    LOCK.write_text(json.dumps(fingerprints(),indent=2)+"\n",encoding="utf8")
    verify(cases,LOCK,"check-v347.json")


if __name__=="__main__":
    main()
