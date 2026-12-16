"""Vocabulaire V2 appris sur train, format BPE V1 inchangé."""
import json
from collections import Counter
from ..data.v2 import ROOT, OUT, sha, read_lines
from .bpe import BPE, chunks, merge, OFFSET, SPECIAL, save_report

VOCAB2 = ROOT/"configs/bpe-v2.json"


def tokenizer():
    meta = json.loads(VOCAB2.read_text(encoding="utf-8"))
    if meta["special"] != SPECIAL:
        raise ValueError("Format invalide")
    return BPE(meta["pairs"])


def fit(text, limit=1024):
    # Pondération des fragments identiques pour accélérer le même algorithme BPE.
    counts = Counter(tuple(s) for s in chunks(text))
    seqs = [(seq, weight) for seq,weight in counts.items() if len(seq)>1]
    pairs = []
    while OFFSET+256+len(pairs) < limit:
        freq = Counter()
        for seq, weight in seqs:
            for pair in zip(seq,seq[1:]):
                freq[pair] += weight
        if not freq or max(freq.values()) < 2:
            break
        pair = min(freq, key=lambda p:(-freq[p],p))
        seqs = [(merge(seq,pair,OFFSET+256+len(pairs)),w) for seq,w in seqs]
        seqs = [(s,w) for s,w in seqs if len(s)>1]
        pairs.append(pair)
    return BPE(pairs)


if __name__ == "__main__":
    raw = (OUT/"train/pretrain.txt").read_bytes()
    text = raw.decode()
    bpe = fit(text)
    VOCAB2.write_text(json.dumps(dict(special=SPECIAL, pairs=bpe.pairs,
                                  train_sha256=sha(raw)))+"\n",encoding="utf-8",newline="\n")
    tok = tokenizer()
    stats = dict(vocab=len(tok.table), tokens=len(tok.encode(text)),
                 tokens_old=len(BPE.load().encode(text)), bytes=len(raw))
    for split in ("train","validation"):
        path = OUT/"train/sft.jsonl" if split=="train" else ROOT/"data/v2/validation.jsonl"
        lengths = []
        for r in read_lines(path):
            q, a = r["instruction"], r.get("response","")
            assert tok.decode(tok.encode(q)) == q and tok.decode(tok.encode(a)) == a
            lengths.append(len(tok.prompt(q))+len(tok.encode(a))+1)
        stats[split+"_max_with_available_fields"] = max(lengths)
    print(stats)
    save_report("bpe-v2",stats)
