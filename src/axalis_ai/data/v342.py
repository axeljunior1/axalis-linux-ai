"""Exemples contrastifs et lots séparés par famille."""
import json
from collections import Counter
from .v341 import ROOT, FORM, DIRS, load, sha, norm, verify, command
from .v34 import VARIABLE

OUT = ROOT/"data/processed/v342"
LOCK = ROOT/"reports/corpus-v342.json"
SOURCE = ROOT/"data/extra-v342.txt"
RESERVE = ROOT/"data/reserve-v342.txt"
PAIRS = (("head","tail"),("words","lines","bytes"),("ls","hidden"),
         ("sort","unique"),("cat","numbered"),("space","usage"),("basename","dirname"))


def create(key,t,part,i,*,folder=None):
    row = dict(id=f"{part}-{key}-{i}",case=i)
    if key not in VARIABLE and key in FORM:
        args = {}
        text = t
    else:
        folder = folder or ("coursier","aurore","mistral")[part]
        leaf = ["vert.txt","page 7.log","dépêche.md","l'eau.csv","carnet.log",
                "sable.txt","test-3.txt","salon.md","été gris.log","lac.csv"][i%10]
        if key in DIRS:
            leaf = leaf.rsplit(".",1)[0]
        p = ("lot 8 " if i%5==1 else "")+folder+"/"+leaf
        fmt = ["« {} »",'"{}"',"“{}”"][i%3]
        values = dict(p=p,n=12+part*21+i%10,q=["M.3","vrai","salle 6","l'info","-AC","a.log","P+","[LOG]","café","x*y"][i%10])
        args = {k:v for k,v in values.items() if "{"+k+"}" in t}
        text = t.format(**{k:v if k=="n" or (k=="p" and i%10 in (0,5)) else fmt.format(v)
                           for k,v in args.items()})
    if key not in FORM:
        return dict(row,kind=key,instruction=text)
    cmd = command(key,args)
    detail = FORM[key][1].format(**args)
    return dict(row,instruction=text,intent=key,args=args,command=cmd,explanation=detail,
                kind="command",response=cmd+"\n"+detail)


def generate(part):
    source = RESERVE if part else SOURCE
    for j,line in enumerate(source.read_text(encoding="utf8").splitlines()):
        key,*templates = line.split("|")
        if not part:
            for n,t in enumerate(templates):
                for i,prefix in enumerate(("Je souhaite obtenir","J’ai besoin de voir","Montre-moi",
                                           "Peux-tu afficher","Il me faudrait","Je veux")):
                    yield create(key,f"{prefix} {t} ?",0,j*100+n*10+i)
        elif key in VARIABLE:
            for i in range(10):
                yield create(key,templates[(part-1)*2+i//5],part,i)
        elif key in FORM:
            yield create(key,templates[part-1],part,0)
        else:
            for i in range(5):
                yield create(key,templates[part-1],part,j*10+i)


def read(part):
    path = OUT/(part+".jsonl")
    if json.loads(LOCK.read_bytes())[part]["sha"]!=sha(path):
        raise ValueError(part)
    return list(map(json.loads,path.read_bytes().splitlines()))


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    stats = dict(source=sha(SOURCE),reserve=sha(RESERVE))
    base = load("train")
    seen = {norm(r["instruction"]) for r in base}
    paths = {r["args"]["p"]:"train" for r in base if r.get("args")}
    cases = []
    for part,name in enumerate(("extra","validation","test")):
        data = list(generate(part))
        for r in data:
            text = norm(r["instruction"])
            if text in seen:
                raise ValueError(text)
            seen.add(text)
            p = r.get("args",{}).get("p")
            if p and paths.setdefault(p,name)!=name:
                raise ValueError(p)
        kinds = Counter(r["kind"] for r in data)
        if part and kinds!=dict(command=201,decline=20,clarify=20):
            raise ValueError(kinds)
        path = OUT/(name+".jsonl")
        path.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data).encode())
        stats[name] = dict(sha=sha(path),rows=len(data),kinds=kinds)
        cases.extend(data)
    LOCK.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    print(stats,flush=True)
    verify(cases,LOCK,"check-v342.json")


if __name__=="__main__":
    build()
