"""Comparaison à volume constant, avec et sans les exemples contrastifs."""
import json
import random
import time
import shlex
import torch
from torch.nn.functional import cross_entropy
from ..model.intent342 import Intent, features
from ..data.v342 import ROOT, LOCK, load, read, sha
from .v341 import CK, restore, SEEDS, peak_mb
from .v34 import DIALOGUE

REPORT = ROOT/"reports/train-v342.json"


def actions(row):
    if row["kind"]!="command":
        return ["@"+row["kind"]]
    words = shlex.split(row["command"])
    # Le dernier -F peut être le motif, le premier est une option de grep.
    for k,v in row["args"].items():
        words[-1-words[::-1].index(str(v))] = "@"+k
    return words


def label(row):
    return row.get("intent",row["kind"])


def expected(row):
    return row["command"] if row["kind"]=="command" else DIALOGUE[row["kind"]]


def fit(seed,mode,train,validation,segments,*,version="v342",lock=LOCK):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    patterns = {}
    for r in train:
        seq = actions(r)
        if patterns.setdefault(label(r),seq)!=seq:
            raise ValueError("Actions incohérentes")
    grams = sorted({f for r in train for f in features(r["instruction"])})
    net = Intent({f:i+1 for i,f in enumerate(grams)},patterns)
    samples = [(net.encode(r["instruction"]),net.names.index(label(r))) for r in train]
    opt = torch.optim.AdamW(net.parameters(),lr=.01)
    questions = [r["instruction"] for r in validation]
    targets = [expected(r) for r in validation]
    best = (-1,-1)
    report = dict(seed=seed,mode=mode,params=sum(p.numel() for p in net.parameters()),epochs=[])
    start = time.perf_counter()
    for epoch in range(8):
        rng.shuffle(samples)
        net.train()
        for i in range(0,len(samples),128):
            ids,y = zip(*samples[i:i+128])
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(ids),torch.tensor(y))
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie")
            loss.backward()
            opt.step()
            if epoch==0 and i==9*128:
                report["pilot_seconds"] = time.perf_counter()-start
        net.eval()
        pred = net.predict(questions,segments)
        counts = {kind:sum(t==line for r,t,(line,_) in zip(validation,targets,pred)
                           if r["kind"]==kind) for kind in ("command","clarify","decline")}
        report["epochs"].append(counts)
        key = (sum(counts.values()),counts["command"])
        if key>best:
            best = key
            report["selected"] = epoch+1
            torch.save(dict(vocab=net.vocab,patterns=patterns,state=net.state_dict(),corpus=sha(lock)),
                       CK/f"{version}-{mode}-{seed}.pt")
    report.update(seconds=time.perf_counter()-start,peak=peak_mb(),best=best)
    print(mode,seed,best,report["epochs"][report["selected"]-1],flush=True)
    return report


def trained(mode,seed,*,version="v342",lock=LOCK):
    state = torch.load(CK/f"{version}-{mode}-{seed}.pt",weights_only=True,map_location="cpu")
    if state["corpus"]!=sha(lock):
        raise ValueError("Corpus différent")
    net = Intent(state["vocab"],state["patterns"])
    net.load_state_dict(state["state"])
    return net.eval()


def main():
    torch.set_num_threads(2)
    val = read("validation")
    old = restore(19,"adapt341")
    segments = [s for _,s in old.predict([r["instruction"] for r in val])]
    base = load("train")
    extra = read("extra")*8
    groups = {label(r):[] for r in base}
    for r in base:
        groups[label(r)].append(r)
    rng = random.Random(342)
    repeat = [rng.choice(groups[label(r)]) for r in extra]
    common = base+[r for r in base if not r.get("args")]*3
    report = dict(corpus=sha(LOCK),samples=len(common)+len(extra),runs=[])
    for seed in SEEDS:
        for mode,added in (("base",repeat),("contrast",extra)):
            report["runs"].append(fit(seed,mode,common+added,val,segments))
    def rank(mode):
        return tuple(sum(r["best"][i] for r in report["runs"] if r["mode"]==mode) for i in range(2))
    mode = max(("base","contrast"),key=rank)
    candidates = [r for r in report["runs"] if r["mode"]==mode]
    report["chosen"] = dict(mode=mode,seed=sorted(candidates,key=lambda r:r["best"])[1]["seed"])
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
