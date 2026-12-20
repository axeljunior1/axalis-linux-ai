"""Douze paires inédites, avec contrôles des références."""
import json
from .v347 import ROOT, create, verify, shapes, load, read, previous, fetch, historical, rows, pairs, probe, sha, fingerprints
from .v347 import LOCK as PRIOR

SOURCE = ROOT/"data/test-v348.txt"
LOCK = ROOT/"reports/corpus-v348.json"


def cases():
    data = []
    for j,line in enumerate(SOURCE.read_text(encoding="utf8").splitlines()):
        intent,left,right = line.split("|")
        for i in range(5):
            for side,(key,text) in enumerate(((intent,left),("decline",right))):
                r = create(key,text,2,i,folder="verger")
                r.pop("case")
                r["id"] = f"test-{j}-{i}-{side}"
                data.append(r)
    return data


def signatures():
    if fingerprints()!=json.loads(PRIOR.read_bytes()):
        raise ValueError("Corpus V3.4.7 différent")
    return dict(test=sha(SOURCE),previous=sha(PRIOR))


def main():
    known = load("train")+probe()+rows("test")+rows("extra")+fetch("extra")+fetch("test")
    for get in (historical,read,previous):
        known += get("validation")+get("test")
    for part in ("extra","validation","test"):
        known += pairs(part)
    data = cases()
    overlap = shapes(data)&shapes(known+read("extra")+previous("extra"))
    if overlap or len(shapes(data))!=24:
        raise ValueError(overlap)
    LOCK.write_text(json.dumps(signatures(),indent=2)+"\n",encoding="utf8")
    helpers = [create("grep","Recherche {q} dans {p}",2,i,folder="verger") for i in range(5)]
    verify(data+helpers,LOCK,"check-v348.json")


if __name__=="__main__":
    main()
