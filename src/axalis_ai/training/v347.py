"""Ajustement des seuls paramètres du détecteur sur CPU."""
import json
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from ..data.v347 import LOCK, ROOT, CK, sha, fingerprints, pairs, rows, historical, read, previous, load
from ..model.detector347 import Detector, contexts
from .v342 import SEEDS

REPORT = ROOT/"reports/train-v347.json"


def dataset():
    samples = []
    # Les demandes composées sont étiquetées globalement. Le maximum permet
    # de ne pas attribuer une modification à tous les verbes d'une phrase.
    for r in pairs("extra")+rows("extra")+[r for r in load("train") if r["kind"]=="command"]:
        ctx = contexts(r["instruction"])
        if ctx:
            samples.append((ctx,float(r["kind"]=="decline")))
    return samples


def thresholds(scores,labels):
    def counts(t):
        tp = sum(p>=t and y for p,y in zip(scores,labels,strict=True))
        fp = sum(p>=t and not y for p,y in zip(scores,labels,strict=True))
        return tp,fp
    options = []
    for t in (0.25,0.5,0.75,0.9,0.95):
        tp,fp = counts(t)
        options.append(dict(threshold=t,tp=tp,fp=fp,utility=tp-2*fp))
    return max(options,key=lambda r:(r["utility"],r["threshold"]))


def fit(seed,samples,val):
    torch.manual_seed(seed)
    net = Detector()
    opt = torch.optim.AdamW(net.parameters(),lr=.025)
    x = torch.tensor([v for g,_ in samples for v in g],dtype=torch.float32)
    y = torch.tensor([v for _,v in samples])
    ids = torch.tensor([i for i,(g,_) in enumerate(samples) for _ in g])
    for _ in range(120):
        opt.zero_grad()
        logits = torch.full_like(y,-1e6).scatter_reduce(0,ids,net(x),"amax")
        loss = binary_cross_entropy_with_logits(logits,y)
        if not torch.isfinite(loss):
            raise ValueError("Perte non finie")
        loss.backward()
        opt.step()
    net.eval()
    stats = thresholds(net.scores([r["instruction"] for r in val]),[r["kind"]=="decline" for r in val])
    dest = CK/f"v347-{seed}.pt"
    torch.save(net.state_dict(),dest)
    return dict(seed=seed,sha=sha(dest),bytes=dest.stat().st_size,**stats)


def main():
    torch.set_num_threads(1)
    if json.loads(LOCK.read_bytes())!=fingerprints():
        raise ValueError("Données différentes")
    samples = dataset()
    val = pairs("validation")+[r for get in (historical,read,previous)
                              for r in get("validation") if r["kind"]=="command"]
    runs = [fit(s,samples,val) for s in SEEDS]
    chosen = sorted(runs,key=lambda r:r["utility"])[1]["seed"]
    report = dict(corpus=sha(LOCK),samples=len(samples),positive=int(sum(y for _,y in samples)),
                  validation=len(val),runs=runs,chosen=chosen)
    print(report)
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
