"""Comparaison de validation. Le test exige une sélection explicite et unique."""
import argparse
import time
import json
from collections import Counter
import torch
from .protocol import BASE, references, LOCK, sha
from ..training.v2 import CARDS, CK, ROOT, tokenizer, restore, read_lines, save_report, peak_mb
from ..training.train import load
from ..tokenizer.bpe import BPE, BOS, USER, ANSWER, PAD, EOS
from ..inference.hybrid import Hybrid, ASK


@torch.no_grad()
def raw(model, tok, questions):
    for start in range(0,len(questions),12):
        batch = [tok.prompt(q) for q in questions[start:start+12]]
        answers = [[] for _ in batch]
        done = set()
        for _ in range(64):
            lengths = [len(seq) for seq in batch]
            x = torch.nn.utils.rnn.pad_sequence([torch.tensor(seq) for seq in batch],True,PAD)
            logits = model(x)[torch.arange(len(batch)),torch.tensor(lengths)-1]
            logits[:,[PAD,BOS,USER,ANSWER]]=-torch.inf
            for i,t in enumerate(logits.argmax(-1).tolist()):
                if i in done:
                    continue
                if t==EOS:
                    done.add(i)
                else:
                    answers[i].append(t)
                    batch[i].append(t)
                    if len(batch[i])>=model.cfg["context_length"]:
                        done.add(i)
            if len(done)==len(batch):
                break
        for ids in answers:
            text=tok.decode(ids,errors="replace")
            yield "raw","",text


def score(rows, outputs):
    results=[]
    for r,(kind,label,text) in zip(rows,outputs,strict=True):
        expected=r.get("intent",r.get("reason"))
        if "intent" in r:
            choices=references(CARDS[expected],r["args"])
            ok=text.partition("\n")[0] in choices
        elif r["kind"]=="clarify":
            ok=(kind=="clarify" and label==expected) or (kind=="raw" and text==ASK[expected])
        else:
            ok=kind=="decline" or (kind=="raw" and text.startswith(("Je me limite","Je ne prends pas","La gestion des archives ne","Cette opération Linux dépasse","Je peux aider sur","Je traite uniquement")) and "\n" not in text)
        results.append(dict(id=r["id"],expected=expected,kind=r["kind"],correct=ok,
                            predicted=label,action=kind,output=text))
    stats={}
    for key in ["clear","rephrase","context","clarify","decline"]+list(CARDS):
        subset=[c for c in results if c["kind"]==key or c["expected"]==key or
                (key=="clear" and c["kind"] in ("context","rephrase"))]
        stats[key]=[sum(c["correct"] for c in subset),len(subset)]
    return dict(stats=stats,cases=results)


def evaluate(name, split):
    rows=read_lines(BASE/(split+".jsonl"))
    questions=[r["instruction"] for r in rows]
    if name=="hybrid":
        obj=Hybrid(torch.load(CK/"v2-hybrid.pt",map_location="cpu",weights_only=True))
        outputs=[obj.predict(q) for q in questions]
    else:
        if name=="pilot":
            model,_=load(CK/"sft-v1.pt")
            tok=BPE.load()
        else:
            model=restore(CK/(name+".pt"))
            tok=tokenizer()
        outputs=list(raw(model.eval(),tok,questions))
    result=score(rows,outputs)
    print(name,result["stats"],flush=True)
    save_report(split+"-"+name,result)
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument("models",nargs="+")
    for name in p.parse_args().models:
        evaluate(name,"validation")
