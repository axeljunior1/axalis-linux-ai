"""V3.1 : sélection neuronale de segments, rendu déterministe."""
import re
import shlex
import unicodedata
import torch
from torch import nn
from ..data.v25.build import catalog
from ..inference.dialogue import WRITE
from ..inference.hybrid import DECLINE
from ..training.v3 import CK

PATH = CK/"v31.pt"
CARDS = catalog()[0]
LABELS = sorted(CARDS)+["clarify","decline"]
ROLES = ["p","n","q"]
ASK = "Précise la tâche, le chemin entre guillemets et les éventuels paramètres."
PART = re.compile(r'«\s*([^»]+?)\s*»|“([^”]+)”|"([^"]+)"|(?<!\w)((?:[\w.+-]*/)+[\w.+-]+|[\w-]+\.[\w-]+|\d+)(?!\w)')


def parse(text):
    spans = []
    def mask(m):
        value = next(x for x in m.groups() if x is not None)
        spans.append(value)
        return " arg "
    return PART.sub(mask,text),spans


def clean(text):
    raw = unicodedata.normalize("NFD",text.casefold())
    return "".join(c for c in raw if not unicodedata.combining(c))


def features(text):
    words = re.findall(r"\w+",clean(text))
    grams = ["w"+w for w in words]*3
    for word in words:
        marked = "^"+word+"$"
        grams.extend(marked[i:i+3] for i in range(len(word)))
    return grams or ["?"]


def describe(value):
    return [int(value.isdecimal()),int("/" in value),int("." in value),
            int(" " in value),int(bool(re.search(r"\.[a-zA-Z]{2,5}$",value)))]


class Pointer(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.EmbeddingBag(len(vocab)+1,64,padding_idx=0)
        self.intent = nn.Sequential(nn.LayerNorm(64),nn.Dropout(.15),nn.Linear(64,len(LABELS)))
        self.role = nn.Sequential(nn.Linear(5,24),nn.GELU(),nn.Linear(24,3))

    def encode(self,question):
        text, spans = parse(question)
        ids = [self.vocab.get(x,0) for x in features(text)]
        return ids,[describe(s) for s in spans],spans

    def forward(self,ids,offsets,values):
        return self.intent(self.emb(ids,offsets)),self.role(values)

    @torch.inference_mode()
    def predict(self,question):
        ids,values,spans = self.encode(question)
        text,_ = parse(question)
        if WRITE.search(clean(text)) or any(not c.isprintable() for c in question):
            return "decline","decline",DECLINE
        scores,roles = self(torch.tensor(ids),torch.tensor([0]),
                            torch.tensor(values,dtype=torch.float).reshape(-1,self.role[0].in_features))
        key = LABELS[int(scores.argmax())]
        if key=="decline":
            return "decline",key,DECLINE
        if key=="clarify" or scores.softmax(-1).max()<.30:
            return "clarify","clarify",ASK
        cmd,detail = CARDS[key]
        required = set(re.findall(r"\{(\w)\}",cmd))
        if len(required)!=len(spans) or any(c in text for c in '«»“”"'):
            return "clarify",key,ASK
        args = {}
        for value,role in zip(spans,roles.argmax(1).tolist()):
            args[ROLES[role]] = value
        if set(args)!=required or ("n" in args and not re.fullmatch(r"[1-9][0-9]{0,4}",args["n"])):
            return "clarify",key,ASK
        line = cmd.format(**{k:shlex.quote(v) for k,v in args.items()})
        return "answer",key,line+"\n"+detail.format(**args)


def load():
    state = torch.load(PATH,map_location="cpu",weights_only=True)
    model = Pointer(state["vocab"])
    model.load_state_dict(state["model"])
    return model.eval()
