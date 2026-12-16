"""Entraînement comparatif des deux profils sur CPU, sans lecture du test."""
import argparse
import json
import time
import torch
from .train import GPT, Run, CK, batch, config, peak_mb, loss
from ..tokenizer.v2 import tokenizer, VOCAB2, OUT, ROOT, read_lines, save_report, sha
from ..tokenizer.bpe import BOS, EOS
from ..data.v2 import EXPLAIN, BASE, references

CARDS = {c["id"]:c for c in json.loads((BASE/"catalog.json").read_text(encoding="utf-8"))}


def target(row):
    if "intent" in row:
        return references(CARDS[row["intent"]],row["args"])[0]+"\n"+EXPLAIN[row["intent"]].format(**row["args"])
    return next(r["response"] for r in read_lines(OUT/"train/sft.jsonl")
                if r.get("reason")==row["reason"])


def make(tok, records, pre=False):
    items = []
    for r in records:
        q = r["instruction"]
        a = r["response"] if "response" in r else target(r)
        if pre:
            items.append(([BOS]+tok.encode(q+"\n"+a)+[EOS],1))
        else:
            prefix = tok.prompt(q)
            items.append((prefix+tok.encode(a)+[EOS],len(prefix)))
    return items


def restore(path):
    state = torch.load(path, weights_only=True,map_location="cpu")
    if state["vocab"] != VOCAB2.read_text(encoding="utf-8"):
        raise ValueError("BPE incorrect")
    model = GPT(state["config"])
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def validate(model, items, records, tok):
    model.eval()
    total, count, hits = 0., 0, 0
    for start in range(0,len(items),10):
        x,y = batch(items[start:start+10])
        logits = model(x)
        total += torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),
                                                   reduction="sum",ignore_index=-100).item()
        count += int((y!=-100).sum())
        preds = logits.argmax(-1)
        for k,r in enumerate(records[start:start+10]):
            if "intent" not in r:
                continue
            begin = items[start+k][1]-1
            n = len(tok.encode(target(r).split("\n")[0]+"\n"))
            hits += int(torch.equal(preds[k,begin:begin+n],y[k,begin:begin+n]))
    return dict(validation_loss=total/count, canonical_prefix_hits=hits)


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    tok = tokenizer()
    rows = read_lines(OUT/"train/sft.jsonl")
    val = read_lines(BASE/"validation.jsonl")
    meta = json.loads((ROOT/"reports/corpus-v2.json").read_text(encoding="utf-8"))
    for name,digest in meta["hashes"].items():
        if sha((OUT/"train"/name).read_bytes())!=digest:
            raise ValueError("Train modifié")
    cfg = config(args.profile)
    cfg["vocab_size"] = len(tok.table)
    model = GPT(cfg)
    vitems = make(tok,val)
    prefix = f"v2-{args.profile}-{args.seed}"
    CK.mkdir(exist_ok=True)
    stats = dict(seed=args.seed,profile=args.profile,threads=4,parameters=sum(p.numel() for p in model.parameters()),epochs=[])
    best = None
    stale = 0
    started = time.perf_counter()
    for phase, epochs in [("pre",args.pre),("sft",args.sft)]:
        if not epochs:
            continue
        items = make(tok, rows, phase=="pre")
        run = Run(model,items,epochs*20,0.001 if phase=="pre" else 0.0006,30)
        run.generator.manual_seed(args.seed)
        run.seed = args.seed
        run.vocab = VOCAB2
        for epoch in range(epochs):
            t = time.perf_counter()
            targets = sum(run.advance() for _ in range(20))
            elapsed = time.perf_counter()-t
            record = dict(phase=phase,epoch=epoch+1,seconds=elapsed,targets=targets,
                          tokens_s=targets/elapsed,train_loss=sum(run.history[-20:])/20,
                          peak_mib=peak_mb(),**validate(model,vitems,val,tok))
            print(record,flush=True)
            stats["epochs"].append(record)
            score = (record["canonical_prefix_hits"],-record["validation_loss"])
            if phase=="sft" and (best is None or score>best):
                best,stale = score,0
                stats["selected_epoch"] = epoch+1
                run.save(CK/(prefix+".pt"))
            elif phase=="sft":
                stale += 1
            run.save(CK/(prefix+"-last.pt"))
            stats.update(total_seconds=time.perf_counter()-started,peak_mib=peak_mb())
            save_report(prefix if args.sft else prefix+"-bench",stats)
            if stale>=3:
                break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("profile",choices=["micro","v1"])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--pre",type=int,default=2)
    p.add_argument("--sft",type=int,default=5)
    main(p.parse_args())
