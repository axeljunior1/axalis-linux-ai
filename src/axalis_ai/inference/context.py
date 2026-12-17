"""Copie locale V3.2. Les indices de contexte ne contiennent pas la valeur cible."""
import re
import torch
from .pointer import Pointer, clean, PART, CK
from .dialogue import NUMBERS

PATH = CK/"v32-context-extra.pt"
VALUES = {w:str(i) for i,w in enumerate(NUMBERS) if i}
COUNT = re.compile(r"(?<!-)\b("+"|".join(sorted(VALUES,key=len,reverse=True))+
                   r")(?=\s+(?:(?:premières?|dernières?|premieres?|dernieres?)\s+)?lignes?\b)",re.I)


def numbers(question):
    # Ne jamais transformer le contenu d'un chemin ou d'un motif.
    def convert(fragment):
        return COUNT.sub(lambda m:VALUES[m[0].lower()],fragment)
    result = []
    end = 0
    for m in PART.finditer(question):
        result.extend((convert(question[end:m.start()]),m[0]))
        end = m.end()
    return "".join(result)+convert(question[end:])


def cues(question):
    last = 0
    result = []
    for m in PART.finditer(question):
        before = clean(question[last:m.start()]).strip()
        after = clean(question[m.end():m.end()+32]).strip()
        result.append([
            bool(re.search(r"\b(dans|sur|fichier|document|journal|parcours|ouvre|de|du|pour)(?: le)?$",before)),
            bool(re.search(r"\b(motif|chaine|texte|sequence|cherche|trouve|contenant|avec|contient|lecture|litteralement|comportant|renferment)\b.{0,14}$",before)),
            bool(re.match(r"(?:tel quel |litteralement )?dans\b|au sens|sans (regex|expression)",after)),
            bool(re.match(r"(?:premieres |dernieres )?lignes?\b",after)),
            bool(re.match(r"comme fichier|,? *cherche|,? *retrouve",after)),
        ])
        last = m.end()
    return result


class Context(Pointer):
    def __init__(self,vocab,context=True):
        super().__init__(vocab)
        self.context = context
        self.role = torch.nn.Sequential(torch.nn.Linear(10,24),torch.nn.GELU(),torch.nn.Linear(24,3))

    def encode(self,question):
        text = numbers(question) if self.context else question
        ids,values,spans = super().encode(text)
        hints = cues(text) if self.context else [[0]*5 for _ in spans]
        return ids,[v+h for v,h in zip(values,hints,strict=True)],spans


def load(path=PATH):
    state = torch.load(path,weights_only=True,map_location="cpu")
    model = Context(state["vocab"],state["context"])
    model.load_state_dict(state["model"])
    return model.eval()
