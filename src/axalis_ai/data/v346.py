"""Les deux membres d'une paire utilisent le même chemin."""
from .v342 import create, ROOT, sha, verify
from .v344 import fetch, previous, read, load
from .v34 import read as historical, norm
from ..inference.pointer import parse

LOCK = ROOT/"reports/corpus-v346.json"


def rows(part):
    folder = {"extra":"vallée","test":"terrasse"}[part]
    source = ROOT/f"data/{part}-v346.txt"
    data = []
    for j,line in enumerate(source.read_text(encoding="utf8").splitlines()):
        a,b,left,right = line.split("|")
        for i in range(5):
            for side,(key,text) in enumerate(((a,left),(b,right))):
                row = create(key,text,2,i,folder=folder)
                row.pop("case")
                row["id"] = f"{part}-{j}-{i}-{side}"
                data.append(row)
    return data


def signatures():
    files = [ROOT/f"reports/corpus-{k}.json" for k in ("v34","v341","v342","v343","v344")]
    files += [ROOT/f"data/{k}-v346.txt" for k in ("test","extra")]
    return {f.name:sha(f) for f in files}


def shapes(data):
    return {norm(parse(r["instruction"])[0]) for r in data}


def main():
    import json
    extra,test = rows("extra"),rows("test")
    known = load("train")+read("extra")+previous("extra")+fetch("extra")
    for get in (historical,read,previous):
        known += get("validation")+get("test")
    known += fetch("test")
    if shapes(test) & shapes(known+extra) or shapes(extra) & shapes(known):
        raise ValueError("Formulations communes", shapes(test)&shapes(known+extra),shapes(extra)&shapes(known))
    LOCK.write_text(json.dumps(signatures(),indent=2)+"\n",encoding="utf8")
    helpers = [create("grep","Recherche {q} dans {p}",2,i,folder=f)
               for i in range(5) for f in ("vallée","terrasse")]
    verify(extra+test+helpers,LOCK,"check-v346.json")


if __name__=="__main__":
    main()
