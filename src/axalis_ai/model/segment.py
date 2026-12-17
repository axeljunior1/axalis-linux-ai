"""Encodeur bidirectionnel et décodeur parallèle de mots Bash et de bornes."""
import re
import shlex
import unicodedata
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from ..data.v341 import ROLES
from ..training.v34 import DIALOGUE

TOKEN = re.compile(r"\d+|[^\W\d_]+|[^\s]",re.UNICODE)
WIDTH = 64
WORDS = 6


def parts(text):
    return [(m.start(),m.end(),m[0]) for m in TOKEN.finditer(text)]


def grams(word):
    w = "".join(c for c in unicodedata.normalize("NFD",word.lower()) if not unicodedata.combining(c))
    if w.isdecimal():
        return ["NUM"]
    s = "^"+w+"$"
    return ["W"+w]*2+[s[i:i+3] for i in range(len(s)-2)][:10]


def features(text,vocab):
    tokens = parts(text)
    if not tokens or len(tokens)>128:
        raise ValueError("Question vide ou trop longue")
    ids = [[vocab.get(g,1) for g in grams(w)] for _,_,w in tokens]
    # Les séparations d'espaces sont pertinentes pour un argument non cité.
    for i,(a,b,_) in enumerate(tokens):
        ids[i] += [2 if a and not text[a-1].isspace() else 3,
                   4 if b<len(text) and not text[b].isspace() else 5]
    return torch.tensor([[6]+[0]*13]+[v+[0]*(14-len(v)) for v in ids]),tokens


def labels(row,tokens):
    values = []
    for key in ROLES:
        if key not in row.get("spans",{}):
            values.extend((0,0))
            continue
        a,b = row["spans"][key]
        values.extend((next(i for i,t in enumerate(tokens,1) if t[0]==a),
                       next(i for i,t in enumerate(tokens,1) if t[1]==b)))
    return values


def actions(row):
    if row["kind"]!="command":
        return ["@"+row["kind"]]
    words = shlex.split(row["command"])
    for k,v in row["args"].items():
        # Les valeurs sont distinctes dans les références du corpus.
        words[words.index(str(v))] = "@"+k
    return words


class SegmentNet(nn.Module):
    def __init__(self,vocab,outputs):
        super().__init__()
        self.vocab,self.outputs = vocab,outputs
        self.embedding = nn.Embedding(len(vocab)+7,WIDTH,padding_idx=0)
        self.position = nn.Embedding(129,WIDTH)
        self.local = nn.Conv1d(WIDTH,WIDTH,3,padding=1)
        self.norm = nn.LayerNorm(WIDTH)
        layer = nn.TransformerEncoderLayer(WIDTH,4,128,.1,batch_first=True,activation="gelu")
        self.encoder = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.boundaries = nn.Linear(WIDTH,6)
        self.pool = nn.Linear(WIDTH,1)
        self.words = nn.Sequential(nn.Linear(WIDTH*2,128),nn.GELU(),nn.Dropout(.1),
                                   nn.Linear(128,WORDS*len(outputs)))

    def forward(self,x):
        pad = x[:,:,0]==0
        h = self.embedding(x).sum(2)/x.ne(0).sum(2,keepdim=True).clamp_min(1).sqrt()
        h = h+self.position(torch.arange(x.shape[1]))*.08
        h = h.masked_fill(pad.unsqueeze(-1),0)
        h = self.norm(h+self.local(h.transpose(1,2)).transpose(1,2))
        h = self.encoder(h,src_key_padding_mask=pad)
        bounds = self.boundaries(h).masked_fill(pad.unsqueeze(-1),-1e5)
        weights = self.pool(h).masked_fill(pad.unsqueeze(-1),-1e5).softmax(1)
        pooled = torch.cat((h[:,0],(h*weights).sum(1)),1)
        return self.words(pooled).view(len(x),WORDS,-1),bounds.transpose(1,2)

    @torch.inference_mode()
    def predict(self,questions):
        items = [features(q,self.vocab) for q in questions]
        words,bounds = self(pad_sequence([x for x,_ in items],batch_first=True))
        results = []
        for q,(_,tokens),ids,ranges in zip(questions,items,words.argmax(-1).tolist(),bounds.argmax(-1).tolist()):
            args = {}
            for k,start,end in zip(ROLES,ranges[::2],ranges[1::2]):
                if 0<start<=end<=len(tokens):
                    args[k] = q[tokens[start-1][0]:tokens[end-1][1]]
            result = []
            for i in ids:
                word = self.outputs[i]
                if word=="@end":
                    break
                if word.startswith("@"):
                    key = word[1:]
                    if key not in args or (key=="n" and not args[key].isdecimal()):
                        result = [DIALOGUE.get(key,DIALOGUE["clarify"])]
                        break
                    word = shlex.quote(args[key])
                result.append(word)
            results.append((" ".join(result),args))
        return results
