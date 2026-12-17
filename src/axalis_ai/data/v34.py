"""Lots imbriqués et réserves V3.4."""
import json
import random
import shlex
import re
from collections import Counter
from difflib import SequenceMatcher
from .v25.build import ROOT, catalog, DIRS, sha, norm
from .v25.check import checked
from ..training.v3 import rows, tokenizer, VOCAB2

OUT = ROOT/"data/processed/v34"
LOCK = ROOT/"reports/corpus-v34.json"
SOURCE = ROOT/"data/reserve-v34.txt"
FORM,VARIABLE = catalog()
SIZES = (5098,10000,20000)
PREFIX = [
    ["Pour une vérification rapide,","Depuis le terminal du bureau,","Sur mon environnement de cours,","Avant de continuer,","Pour renseigner mon ticket,"],
    ["Sur le poste de prêt,","Pendant ma session distante,","Pour un compte rendu,","Dans mon atelier Linux,","En travaillant sous Bash,"]
]


def question(key,t,p,i,group,split=0):
    path = p.rsplit(".",1)[0] if key in DIRS else p
    values = dict(p=path,n=1+(i*13)%99,q=["A.7","fin ici","-F","x*y","soleil.log","[X]","l'eau","b+","Z9","été"][i%10])
    if split:
        values.update(n=41+10*split+i,q=("V" if split==1 else "T")+values["q"])
    args = {k:v for k,v in values.items() if "{"+k+"}" in t}
    fmt = ("« {} »",'"{}"',"“{}”")[i%3]
    instruction = t.format(**{k:fmt.format(v) if k!="n" else v for k,v in args.items()})
    row = dict(instruction=instruction,group=group,args=args)
    if key not in FORM:
        kind = "clarify" if key in ("fichier","nombre","motif","unité","objectif","volume") else "decline"
        return dict(row,kind=kind,reason=key)
    cmd,exp = FORM[key]
    line = cmd.format(**{k:shlex.quote(str(v)) for k,v in args.items()})
    exp = exp.format(**args)
    return dict(row,kind="command",intent=key,command=line,explanation=exp,response=line+"\n"+exp)


def reserve(split):
    names = ("porte.txt|bilan nord.log|étang.csv|l'orage.md|-clé.txt|journal mai.txt|vallon.log|vélo.md|l'onde.txt|fruit.csv",
             "grotte.log|hiver doux.txt|départ.md|l'étape.csv|-roc.txt|baie.txt|suivi mars.log|île.csv|l'oie.md|preuve.txt")[split-1].split("|")
    for line in SOURCE.read_text(encoding="utf8").splitlines():
        key,*templates = line.split("|")
        for i,name in enumerate(names):
            index = 2*(split-1)+i//5
            t = templates[index]
            if key not in VARIABLE:
                t = PREFIX[split-1][i%5]+" "+t
            folder = ("estuaire","lagune")[split-1]+str(i%3)
            yield question(key,t,folder+"/"+name,i,f"{key}-reserve-{index}",split)


def train():
    base = rows("train")
    rng = random.Random(340)
    folders = "atelier albums presse index musique clients équipe école archives forêt -documents livraisons sorties nord projets brouillons sources".split()
    names = "texte|mise à jour|avril|compte rendu|l'été|recettes|état|ma liste|plans|liste|code|signal|récit|annexe|notes|l'avis|point|tâches|données|résultat|livres|réglages|chapitre|budget".split("|")
    paths = [f"{folder}/{name}-{j}.{['txt','log','csv','md'][j%4]}" for folder in folders for name in names for j in range(1,4)]
    rng.shuffle(paths)
    add = []
    new = {key:[] for key in VARIABLE}
    for line in (ROOT/"data/extra-v32.txt").read_text(encoding="utf8").splitlines():
        key,t = line.split("|")
        new[key].append(t)
    for key,original in VARIABLE.items():
        templates = original[:12]+new[key]
        order = list(range(len(templates)))
        for i,p in enumerate(paths[:744]):
            if i%len(order)==0:
                rng.shuffle(order)
            k = order[i%len(order)]
            add.append(question(key,templates[k],p,i,f"{key}-{k}"))
    for prefix in ("Bonjour,","Je débute sous Linux.","Pour mon exercice,","Sur ce PC,"):
        for r in base:
            if not r.get("args"):
                add.append(dict(r,instruction=prefix+" "+r["instruction"]))
    add = add[:SIZES[-1]-len(base)]
    rng.shuffle(add)
    return base+add


def read(name):
    meta = json.loads(LOCK.read_bytes())
    path = OUT/(name+".jsonl")
    if sha(path)!=meta[name]["sha"] or sha(VOCAB2)!=meta["bpe"]:
        raise ValueError(name)
    return list(map(json.loads,path.read_bytes().splitlines()))


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    stats = dict(source=sha(SOURCE),extra=sha(ROOT/"data/extra-v32.txt"),bpe=sha(VOCAB2))
    tok = tokenizer()
    seen,paths,shapes = set(),{},{}
    for name,data in [("train",train()),("validation",list(reserve(1))),("test",list(reserve(2)))]:
        counts = Counter()
        for i,r in enumerate(data):
            r["id"] = f"{name}-{i}"
            q = norm(r["instruction"])
            if q in seen:
                raise ValueError(q)
            seen.add(q)
            p = r.get("args",{}).get("p")
            if p and paths.setdefault(p,name)!=name:
                raise ValueError(p)
            shape = norm(re.sub(r'«[^»]+»|“[^”]+”|"[^"]+"|\b\d+\b'," ARG ",r["instruction"]))
            if shape not in shapes:
                if name!="train":
                    for other,part in shapes.items():
                        if part!=name and abs(len(other)-len(shape))<10:
                            seq = SequenceMatcher(None,other,shape)
                            if seq.quick_ratio()>.94 and seq.ratio()>.94:
                                raise ValueError((shape,other))
                shapes[shape] = name
            if shapes[shape]!=name:
                raise ValueError(shape)
            if r["kind"]=="command":
                checked(r)
                counts[r["intent"]]+=1
        kinds = Counter(r["kind"] for r in data)
        if name!="train" and (kinds!=dict(command=300,clarify=60,decline=60) or len(counts)!=30 or set(counts.values())!={10}):
            raise ValueError(kinds)
        path = OUT/(name+".jsonl")
        path.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data).encode())
        stats[name] = dict(sha=sha(path),rows=len(data),groups=len({r["group"] for r in data}),kinds=kinds)
        print(name,stats[name],flush=True)
    tokens = 0
    stats["tokens"] = {}
    for i,r in enumerate(list(map(json.loads,(OUT/"train.jsonl").read_bytes().splitlines())),1):
        tokens += len(tok.encode(r["instruction"]+"\n"+r["response"]))
        if i in SIZES:
            stats["tokens"][i] = tokens
    LOCK.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    build()
