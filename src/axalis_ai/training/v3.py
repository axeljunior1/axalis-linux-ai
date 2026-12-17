"""Comparaison V3 à budget égal en exemples, sans accès au test."""
import json
import random
import time
import torch
from .v2 import make, tokenizer, VOCAB2
from .train import GPT, config, CK, batch, loss, peak_mb
from ..data.v25.build import OUT, REPORT, ROOT, sha

SEED = 73
BATCH = 24


def rows(split):
    report = json.loads(REPORT.read_bytes())
    path = OUT/(split+".jsonl")
    if sha(path) != report[split]["sha256"] or sha(VOCAB2) != report["inputs"]["configs/bpe-v2.json"]:
        raise ValueError("Données ou BPE modifiés")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def batches(items, epoch):
    # Longueurs proches pour limiter le remplissage, ordre mélangé.
    rng = random.Random(SEED+epoch)
    order = items.copy()
    rng.shuffle(order)
    order.sort(key=lambda x: len(x[0]) + rng.randrange(12))
    groups = [order[i:i+BATCH] for i in range(0,len(order),BATCH)]
    rng.shuffle(groups)
    return groups


@torch.no_grad()
def evaluate(model, items):
    model.eval()
    total = count = exact = 0
    for group in batches(items, 0):
        x,y = batch(group)
        scores = model(x)
        total += torch.nn.functional.cross_entropy(scores.flatten(0,1),y.flatten(),
                    ignore_index=-100,reduction="sum").item()
        count += int((y!=-100).sum())
        exact += int(((scores.argmax(-1)==y)|(y==-100)).all(1).sum())
    return dict(validation_loss=total/count, full_matches=exact)


def run(profile, train, val, tok):
    torch.manual_seed(SEED)
    cfg = dict(config(profile), context_length=256, vocab_size=len(tok.table))
    model = GPT(cfg)
    stats = dict(profile=profile,config=cfg,seed=SEED,threads=4,batch=BATCH,
                 corpus=sha(REPORT),parameters=sum(p.numel() for p in model.parameters()),epochs=[])
    if max(len(ids) for ids,_ in train+val)>256:
        raise ValueError("Contexte insuffisant")
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    best = float("inf")
    for epoch,lr in enumerate([.001,.00075,.0004,.0002]):
        model.train()
        opt.param_groups[0]["lr"] = lr
        start = time.perf_counter()
        tokens = 0
        for step,group in enumerate(batches(train,epoch),1):
            opt.zero_grad(set_to_none=True)
            value = loss(model,batch(group))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            tokens += sum(len(ids)-1 for ids,_ in group)
            if step==10 and epoch==0:
                stats["pilot_seconds"] = time.perf_counter()-start
                print(profile,stats["parameters"],"10 batches",stats["pilot_seconds"],peak_mb(),flush=True)
        seconds = time.perf_counter()-start
        result = dict(evaluate(model,val),lr=lr,seconds=seconds,tokens_s=tokens/seconds,
                      process_peak_mib=peak_mb())
        print(profile,epoch+1,result,flush=True)
        stats["epochs"].append(result)
        if result["validation_loss"] < best:
            best = result["validation_loss"]
            stats["selected_epoch"] = epoch+1
            CK.mkdir(exist_ok=True)
            torch.save(dict(model=model.state_dict(),config=cfg,vocab=VOCAB2.read_text(encoding="utf8"),
                            corpus=sha(REPORT)),CK/f"v3-{profile}.pt")
        (ROOT/f"reports/v3-{profile}.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    torch.set_num_threads(4)
    tok = tokenizer()
    train,val = [make(tok,rows(s)) for s in ("train","validation")]
    for profile in ("micro","v1"):
        run(profile,train,val,tok)
