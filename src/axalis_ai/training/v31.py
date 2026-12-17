"""Entraînement supervisé des intentions et des rôles des segments."""
import json
import random
import time
import re
import torch
from torch.nn.functional import cross_entropy
from .v3 import rows, ROOT, SEED, peak_mb
from ..inference.pointer import Pointer, parse, features, LABELS, ROLES, PATH


def augment(data):
    rng = random.Random(SEED)
    for r in data:
        args = r.get("args",{})
        if not args:
            yield r
            continue
        unique = rng.randrange(1000000)
        base = rng.choice(["atelier","réseau nord","l'équipe","-local","sauvegarde/mai"])
        name = rng.choice(["article","mon bilan","réglages","l'essai","journal"])
        path = f"{base}/{name}-{unique}"
        if "." in args["p"]:
            path += rng.choice([".md",".txt",".csv",".log"])
        q = r["instruction"].replace(args["p"],path)
        new = dict(args,p=path)
        if "n" in args:
            new["n"] = rng.randint(51,999)
            q = re.sub(r"\b"+str(args["n"])+r"\b",str(new["n"]),q,count=1)
        if "q" in args:
            new["q"] = rng.choice(["ok","B.2","[LOG]","c'est fini","sans objet","-INFO"])
            q = q.replace(args["q"],new["q"])
        yield dict(instruction=q,args=new,intent=r["intent"],kind="command")


def pack(group):
    flat,offset,values,labels,target = [],[],[],[],[]
    for ids,v,label,roles in group:
        offset.append(len(flat))
        flat.extend(ids)
        values.extend(v)
        labels.append(label)
        target.extend(roles)
    return (torch.tensor(flat),torch.tensor(offset),torch.tensor(values,dtype=torch.float).reshape(-1,5),
            torch.tensor(labels),torch.tensor(target,dtype=torch.long))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train = rows("train")
    val = rows("validation")
    extra = list(augment(train))
    data = train + [r for r in extra if r.get("args")]
    vocab = sorted({f for r in data for f in features(parse(r["instruction"])[0])})
    model = Pointer({f:i+1 for i,f in enumerate(vocab)})
    items = []
    for r in data:
        ids,v,spans = model.encode(r["instruction"])
        lookup = {str(x):ROLES.index(k) for k,x in r.get("args",{}).items()}
        if not set(lookup).issubset(spans):
            raise ValueError(r["instruction"])
        roles = [lookup.get(s,-100) for s in spans]
        item = ids,v,LABELS.index(r.get("intent",r["kind"])),roles
        items.extend([item]*(1 if lookup else 6))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.01)
    rng = random.Random(SEED)
    start = time.perf_counter()
    stats = dict(seed=SEED,train=len(data),paths=len({r["args"]["p"] for r in data if r.get("args")}),
                 parameters=sum(p.numel() for p in model.parameters()),validation=[])
    best = -1
    for epoch in range(10):
        model.train()
        rng.shuffle(items)
        for i in range(0,len(items),128):
            ids,offset,values,labels,target = pack(items[i:i+128])
            scores,roles = model(ids,offset,values)
            loss = cross_entropy(scores,labels)
            if (target!=-100).any():
                loss = loss + cross_entropy(roles,target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        hits = sum(model.predict(r["instruction"])[2].split("\n")[0]==r["command"]
                   for r in val if "command" in r)
        stats["validation"].append(hits)
        print(epoch+1,hits,flush=True)
        if hits>best:
            best = hits
            stats["selected_epoch"] = epoch+1
            torch.save(dict(model=model.state_dict(),vocab=model.vocab),PATH)
    stats.update(seconds=time.perf_counter()-start,peak_mib=peak_mb())
    (ROOT/"reports/training-v31.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
