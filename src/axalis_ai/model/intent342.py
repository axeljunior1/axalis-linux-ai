"""Décision sur des séquences d'actions observées en entraînement."""
import re
import shlex
import torch
from torch import nn
from ..inference.pointer import clean, parse
from ..training.v34 import DIALOGUE


def features(text):
    masked,values = parse(text)
    words = re.findall(r"\w+",clean(masked))
    features = ["w:"+w for w in words]*3
    for w in words:
        s = "^"+w+"$"
        features.extend(s[i:i+3] for i in range(len(s)-2))
    features += ["b:"+a+" "+b for a,b in zip(words,words[1:])]*2
    for i,w in enumerate(words):
        if w in ("sans","sauf","excluant","ignorant","aucun","pas","ni","hors"):
            features.extend("neg:"+v for v in words[i+1:i+6])
    features += ["args:"+str(len(values)), "numbers:"+str(sum(v.isdecimal() for v in values))]
    return features


def render(seq,segments):
    result = []
    for action in seq:
        if action.startswith("@"):
            role = action[1:]
            if role in DIALOGUE:
                return DIALOGUE[role]
            value = segments.get(role,"")
            if (not value or not value.isprintable() or
                    (role=="n" and not re.fullmatch(r"[1-9][0-9]{0,4}",value))):
                return DIALOGUE["clarify"]
            result.append(shlex.quote(value))
        else:
            result.append(action)
    return " ".join(result)


class Intent(nn.Module):
    def __init__(self,vocab,patterns):
        super().__init__()
        self.vocab = vocab
        self.patterns = patterns
        self.names = sorted(patterns)
        self.emb = nn.EmbeddingBag(len(vocab)+1,48,padding_idx=0)
        self.head = nn.Sequential(nn.LayerNorm(48),nn.Dropout(.2),nn.Linear(48,len(self.names)))

    def encode(self,q):
        return [self.vocab.get(x,0) for x in features(q)]

    def forward(self,items):
        flat,offset = [],[]
        for ids in items:
            offset.append(len(flat))
            flat.extend(ids)
        return self.head(self.emb(torch.tensor(flat),torch.tensor(offset)))

    @torch.inference_mode()
    def classify(self,questions):
        logits = self([self.encode(q) for q in questions])
        return [self.names[i] for i in logits.argmax(1).tolist()]

    def predict(self,questions,segments):
        keys = self.classify(questions)
        return [(render(self.patterns[k],s),k) for k,s in zip(keys,segments,strict=True)]
