"""Chronométrage sur validation et sélection figée, sans ouvrir le test."""
import json
import time
import torch
from ..training.v2 import BASE, CK, ROOT, tokenizer, read_lines, save_report, sha, peak_mb
from ..inference.hybrid import Hybrid
from .protocol import LOCK

FILES = ["src/axalis_ai/inference/hybrid.py","src/axalis_ai/evaluation/v2.py",
         "src/axalis_ai/evaluation/protocol.py","src/axalis_ai/data/v2.py",
         "src/axalis_ai/training/v2.py","configs/bpe-v2.json","data/v2/catalog.json"]


def signatures():
    return {f:sha((ROOT/f).read_text(encoding="utf-8-sig").encode()) for f in FILES}


def get_model():
    return Hybrid(torch.load(CK/"v2-hybrid.pt",map_location="cpu",weights_only=True))


def benchmark():
    torch.set_num_threads(2)
    model=get_model()
    tok=tokenizer()
    val=read_lines(BASE/"validation.jsonl")
    prompts=[val[i]["instruction"] for i in range(0,120,4)]
    for q in prompts[:5]:
        model.predict(q)
    samples=[]
    for q in prompts:
        start=time.perf_counter()
        response=model.predict(q)[2]
        elapsed=time.perf_counter()-start
        samples.append(dict(tokens=len(tok.encode(response)),ms=elapsed*1000))
    stats=dict(samples=samples,peak_mib=peak_mb(),threads=2,
               checkpoint_bytes=(CK/"v2-hybrid.pt").stat().st_size,
               p95_ms=sorted(s["ms"] for s in samples)[28],
               equivalent_tokens_s=1000*sum(s["tokens"] for s in samples)/sum(s["ms"] for s in samples),
               under_one_second=sum(s["ms"]<1000 for s in samples))
    save_report("hybrid-latency",stats)
    print({k:v for k,v in stats.items() if k!="samples"})
    return stats


if __name__=="__main__":
    benchmark()
