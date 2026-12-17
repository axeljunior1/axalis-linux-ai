"""Trois initialisations, sélection par commandes exactes sur validation."""
import json
import random
import time
import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence
from ..model.segment import SegmentNet, parts, grams, features, actions, labels, WORDS
from ..data.v341 import ROOT, LOCK, load, sha
from .v34 import CK, SEEDS, peak_mb

REPORT = ROOT/"reports/train-v341.json"


def prepare(data):
    vocab = {g:i for i,g in enumerate(sorted({g for r in data for _,_,w in parts(r["instruction"])
                                             for g in grams(w)}),7)}
    outputs = ["@end"]+sorted({w for r in data for w in actions(r)})
    return vocab,outputs,encode(data,vocab,outputs)


def encode(data,vocab,outputs):
    items = []
    for r in data:
        x,tokens = features(r["instruction"],vocab)
        ids = [outputs.index(w) for w in actions(r)]
        assert len(ids)<WORDS
        target = ids+[0]+[-100]*(WORDS-len(ids)-1)
        items.append((x,target,labels(r,tokens)))
    return items


def metrics(net,data):
    results = net.predict([r["instruction"] for r in data])
    return dict(exact=sum(line==r["command"] for r,(line,_) in zip(data,results)),
                paths=sum(args.get("p")==r["args"]["p"] for r,(_,args) in zip(data,results)))


def train(seed,vocab,outputs,items,val,base=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = base if base is not None else SegmentNet(vocab,outputs)
    prefix = 'adapt341' if base is not None else 'v341'
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    best = (-1,-1)
    report = dict(seed=seed,params=sum(p.numel() for p in net.parameters()),epochs=[])
    rates = [.0007,.00035] if base is not None else [.003,.002,.001,.0005]
    for epoch,lr in enumerate(rates,1):
        net.train()
        opt.param_groups[0]["lr"] = lr
        order = sorted(items,key=lambda r:len(r[0])+rng.uniform(0,8))
        batches = [order[i:i+96] for i in range(0,len(order),96)]
        rng.shuffle(batches)
        begin = time.perf_counter()
        for step,group in enumerate(batches,1):
            xs,target,spans = zip(*group)
            opt.zero_grad(set_to_none=True)
            out,bounds = net(pad_sequence(xs,batch_first=True))
            span_loss = cross_entropy(bounds.flatten(0,1),torch.tensor(spans).flatten())
            loss = cross_entropy(out.flatten(0,1),torch.tensor(target).flatten())+span_loss
            if not torch.isfinite(loss):
                raise ValueError("Perte invalide")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==10 and epoch==1:
                report["pilot_s"] = time.perf_counter()-begin
                print(seed,"pilot",report["pilot_s"],flush=True)
        seconds = time.perf_counter()-begin
        net.eval()
        score = metrics(net,val)
        report["epochs"].append(dict(score,seconds=seconds,peak_mib=peak_mb()))
        print(seed,epoch,score,seconds,flush=True)
        if (score["exact"],score["paths"])>best:
            best = score["exact"],score["paths"]
            report["selected"] = epoch
            torch.save(dict(vocab=vocab,outputs=outputs,weights=net.state_dict(),corpus=sha(LOCK)),
                       CK/f"{prefix}-{seed}.pt")
    report["best"] = best
    return report


def restore(seed,prefix='v341'):
    state = torch.load(CK/f"{prefix}-{seed}.pt",weights_only=True,map_location="cpu")
    if state["corpus"]!=sha(LOCK):
        raise ValueError("Corpus différent")
    net = SegmentNet(state["vocab"],state["outputs"])
    net.load_state_dict(state["weights"])
    return net.eval()


def main():
    torch.set_num_threads(4)
    val = load("validation")
    vocab,outputs,items = prepare(load("train"))
    report = dict(corpus=sha(LOCK),runs=[])
    for seed in SEEDS:
        report["runs"].append(train(seed,vocab,outputs,items,val))
        if len(report["runs"])==3:
            report["chosen"] = sorted(report["runs"],key=lambda r:r["best"])[1]["seed"]
        REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
