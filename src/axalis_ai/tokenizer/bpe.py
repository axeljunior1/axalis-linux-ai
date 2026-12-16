"""BPE déterministe par octets, sans modèle externe."""
import json
import re
from collections import Counter
from ..data.prepare import ROOT, build, read_lines, sha

PAD, BOS, EOS, USER, ANSWER = range(5)
SPECIAL = ["PAD", "BOS", "EOS", "USER", "ANSWER"]
OFFSET = len(SPECIAL)
DATA = ROOT / "data/processed/v1"
VOCAB = ROOT / "configs/bpe.json"


def chunks(text):
    return [[OFFSET+b for b in part.encode()] for part in
            re.findall(r"\w+|[^\w\s]+|\s+", text)]


def merge(seq, pair, token):
    result = []
    i = 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return result


class BPE:
    def __init__(self, pairs):
        self.pairs = [tuple(p) for p in pairs]
        self.table = [b""]*OFFSET + [bytes([n]) for n in range(256)]
        self.rank = {}
        for a, b in self.pairs:
            self.rank[a, b] = len(self.table)
            self.table.append(self.table[a]+self.table[b])

    @classmethod
    def fit(cls, text, limit=4096):
        seqs = chunks(text)
        pairs = []
        while OFFSET+256+len(pairs) < limit:
            counts = Counter(p for seq in seqs for p in zip(seq, seq[1:]))
            if not counts or max(counts.values()) < 2:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            seqs = [merge(s, pair, OFFSET+256+len(pairs)) for s in seqs]
            pairs.append(pair)
        return cls(pairs)

    def encode(self, text):
        result = []
        for seq in chunks(text):
            while len(seq) > 1:
                found = [(self.rank[p], p) for p in zip(seq, seq[1:]) if p in self.rank]
                if not found:
                    break
                token, pair = min(found)
                seq = merge(seq, pair, token)
            result.extend(seq)
        return result

    def decode(self, ids, errors="strict"):
        return b"".join(self.table[i] for i in ids).decode(errors=errors)

    def prompt(self, text):
        return [BOS, USER]+self.encode(text)+[ANSWER]

    @classmethod
    def load(cls):
        config = json.loads(VOCAB.read_text(encoding="utf-8"))
        if config["special"] != SPECIAL:
            raise ValueError("Tokens réservés incompatibles")
        return cls(config["pairs"])


def rows(split):
    return read_lines(DATA / split / "sft.jsonl")


def save_report(name, report):
    (ROOT / "reports" / (name+".json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
    raw = (DATA/"train/pretrain.txt").read_bytes()
    text = raw.decode()
    bpe = BPE.fit(text)
    VOCAB.write_text(json.dumps(dict(special=SPECIAL, pairs=bpe.pairs,
                                  train_sha256=sha(raw)))+"\n", encoding="utf-8", newline="\n")
    bpe = BPE.load()
    stats = dict(vocab=len(bpe.table), merges=len(bpe.pairs), bytes=len(raw),
                 pretrain_tokens=len(bpe.encode(text)))
    for split in ("train", "validation", "test"):
        lengths = [len(bpe.prompt(r["instruction"]))+len(bpe.encode(r["response"]))+1
                   for r in rows(split)]
        stats[split] = dict(total=sum(lengths), longest=max(lengths))
    save_report("tokenizer", stats)
    print(stats)
