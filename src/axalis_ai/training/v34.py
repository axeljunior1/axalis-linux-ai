"""Curriculum commun, trois graines appariées, boîte de test fermée."""
import random
import time
import json
import torch
from torch.nn.functional import nll_loss
from .train import CK, peak_mb, batch
from ..model.copy34 import Decoder
from ..data.v34 import read, LOCK, ROOT, sha, tokenizer, SIZES
from ..tokenizer.bpe import EOS

SEEDS = (73,42,19)
MODES = ("plain","copy")
RUN = ROOT/"reports/train-v34.json"
DIALOGUE = {"clarify":"Peux-tu préciser ta demande ?", "decline":"Cette demande sort du cadre Linux."}


def target(row):
    return row["response"] if row["kind"]=="command" else DIALOGUE[row["kind"]]


def encode(data,tok):
    items = []
    for row in data:
        p = tok.prompt(row["instruction"])
        ids = p+tok.encode(target(row))+[EOS]
        if len(ids)>256:
            raise ValueError("Contexte insuffisant")
        items.append((ids,len(p)))
    return items


def groups(data,rng):
    order = sorted(data,key=lambda e:len(e[0])+rng.uniform(0,12))
    result = [order[i:i+24] for i in range(0,len(order),24)]
    rng.shuffle(result)
    return result


def pack(group):
    x,y = batch(group)
    start = torch.tensor([n-1 for _,n in group])
    pos = start[:,None]+torch.arange(max(len(ids)-n for ids,n in group))
    labels = y.gather(1,pos.clamp_max(y.size(1)-1))
    labels[pos>=y.size(1)] = -100
    return x,pos.clamp_max(y.size(1)-1),labels


@torch.inference_mode()
def validate(model,valid):
    model.eval()
    total = size = correct = 0
    for g in groups(valid,random.Random(1)):
        x,p,y = pack(g)
        scores = model(x,p)
        total += float(nll_loss(scores.flatten(0,1),y.flatten(),reduction="sum"))
        size += int((y!=-100).sum())
        correct += int(((scores.argmax(-1)==y)|(y==-100)).all(1).sum())
    if not size or not 0 <= total < float("inf"):
        raise ValueError("Validation non finie")
    return dict(loss=total/size,exact=correct)


def run(mode,seed,train,val):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = Decoder(mode)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    stats = dict(seed=seed,mode=mode,params=sum(p.numel() for p in net.parameters()),stages=[])
    start = 0
    for size,lr in zip(SIZES,(.0015,.001,.0006)):
        net.train()
        opt.param_groups[0]["lr"] = lr
        examples = train[start:size]
        # Répéter les catégories rares dans chaque tranche.
        examples = examples+[e for e in train[:size] if e[2]]*2
        batches = groups([(ids,n) for ids,n,_ in examples],rng)
        begin = time.perf_counter()
        tokens = 0
        for step,g in enumerate(batches,1):
            x,p,y = pack(g)
            tokens += sum(len(ids)-1 for ids,_ in g)
            opt.zero_grad(set_to_none=True)
            out = net(x,p)
            loss = nll_loss(out.flatten(0,1),y.flatten())
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==10 and start==0:
                stats["pilot_s"] = time.perf_counter()-begin
                print(mode,seed,"pilot",stats["pilot_s"],peak_mb(),flush=True)
        seconds = time.perf_counter()-begin
        result = dict(size=size,seconds=seconds,tokens=tokens,tokens_s=tokens/seconds,
                      peak_process_mib=peak_mb(),**validate(net,val))
        print(mode,seed,result,flush=True)
        stats["stages"].append(result)
        torch.save(net.state_dict(),CK/f"v34-{mode}-{seed}-{size}.pt")
        start = size
    return stats


def main():
    torch.set_num_threads(4)
    tok = tokenizer()
    rows = read("train")
    train = [(ids,n,not row.get("args")) for (ids,n),row in zip(encode(rows,tok),rows)]
    val = encode(read("validation"),tok)
    report = dict(corpus=sha(LOCK),runs=[])
    for seed in SEEDS:
        for mode in MODES:
            report["runs"].append(run(mode,seed,train,val))
            RUN.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
