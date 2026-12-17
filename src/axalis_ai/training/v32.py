"""Plan factoriel à nombre de mises à jour constant."""
import json
import random
import time
import torch
from torch.nn.functional import cross_entropy
from .v3 import rows, ROOT, SEED, peak_mb, CK, sha
from .v31 import augment
from ..inference.pointer import parse, features, LABELS, ROLES
from ..inference.context import Context
from ..data.v25.build import DIRS

EXTRA = ROOT/"data/extra-v32.txt"


def additions():
    for line in EXTRA.read_text(encoding="utf8").splitlines():
        key,t = line.split("|")
        for i in range(24):
            p = ["vague","bilan soir","stock/juin","lot-7","l'album","essais"][i%6]+str(i)
            if key not in DIRS:
                p += [".txt",".log",".csv",".md"][i%4]
            args = dict(p=p)
            if key=="grep":
                args["q"] = ["alerte.log","45","sortie/erreur","!OK","ligne 9","l'été","total.csv","info"][i%8]
            if key in ("head","tail"):
                args["n"] = 48+i*7
            q = t.format(**{k:v if k=="n" else f"« {v} »" for k,v in args.items()})
            yield dict(instruction=q,args=args,intent=key,kind="command")


def pack(group):
    flat,offset,values,labels,target = [],[],[],[],[]
    for ids,v,label,roles in group:
        offset.append(len(flat))
        flat.extend(ids)
        values.extend(v)
        labels.append(label)
        target.extend(roles)
    return (torch.tensor(flat),torch.tensor(offset),torch.tensor(values,dtype=torch.float).reshape(-1,10),
            torch.tensor(labels),torch.tensor(target,dtype=torch.long))


def fit(data,val,vocab,context,extra):
    name = ("context" if context else "shape")+("-extra" if extra else "-base")
    torch.manual_seed(SEED)
    model = Context(vocab,context)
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

        if hits>best:
            best = hits
            stats["selected_epoch"] = epoch+1
            torch.save(dict(model=model.state_dict(),vocab=vocab,context=context),CK/f"v32-{name}.pt")
    stats.update(seconds=time.perf_counter()-start,peak_mib=peak_mb())
    print(name,stats,flush=True)
    return name,stats


def main():
    torch.set_num_threads(2)
    train = rows("train")
    val = rows("validation")
    base = train+[r for r in augment(train) if r.get("args")]
    extra = list(additions())
    # Contrôle apparié par intention et volume, sans phrases nouvelles.
    rng = random.Random(SEED)
    by_key = {k:[r for r in base if r.get("intent")==k] for k in LABELS}
    repeats = [rng.choice(by_key[r["intent"]]) for r in extra]
    tokens = sorted({f for r in base+extra for f in features(parse(r["instruction"])[0])})
    vocab = {f:i+1 for i,f in enumerate(tokens)}
    stats = dict(extra_sha=sha(EXTRA),extra=len(extra),base=len(base),profiles={})
    for context in (False,True):
        for added in (False,True):
            name,result = fit(base+(extra if added else repeats),val,vocab,context,added)
            stats["profiles"][name] = result
    (ROOT/"reports/training-v32.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
