"""Détecteur local de modification, distinct de la tête d'intention."""
import re
import torch
from torch import nn
from ..inference.pointer import clean, parse
from ..training.v34 import DIALOGUE

ACTION = re.compile(
    r"(?:supprim|suppress|effac|renomm|deplac|ecras|modifi|remplac|ajout|"
    r"enregistr|sauvegard|chang|install|creer|reecri|ecri|vid(?:e|er|ant)|chmod|rm)\w*")
LIMIT = {"mais","puis","ensuite","et","avant","apres"}
NEG = {"sans","ne","n","ni","evite","evitant","pas","aucun"}


def contexts(question):
    words = re.findall(r"\w+",clean(parse(question)[0]))
    result = []
    for i,w in enumerate(words):
        if not ACTION.fullmatch(w):
            continue
        left = words[max(0,i-5):i]
        right = words[i+1:i+5]
        start = max((j+1 for j,t in enumerate(left) if t in LIMIT),default=0)
        scope = left[start:]
        result.append([
            bool(NEG.intersection(scope)), bool({"pas","rien","jamais"}.intersection(right[:2])),
            "sans" in scope, "ni" in scope, bool(LIMIT.intersection(left)),
            bool({"doublons","repetitions","doubles"}.intersection(right)),
            w in ("vide","vides") and bool({"ligne","lignes","meme"}.intersection(left[-3:])),
            w.startswith(("supprim","effac","vid")), w.startswith(("ecri","ajout","enregistr")),
            bool({"fichier","document","arg","dossier"}.intersection(right)),
        ])
    return result


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(10,12),nn.Tanh(),nn.Linear(12,1))

    def forward(self,x):
        return self.layers(x).flatten()

    @torch.inference_mode()
    def scores(self,questions):
        groups = [contexts(q) for q in questions]
        flat = [v for g in groups for v in g]
        probs = iter(self(torch.tensor(flat,dtype=torch.float32)).sigmoid().tolist() if flat else [])
        return [max((next(probs) for _ in g),default=0.) for g in groups]


def combine(lines,scores,threshold):
    return [DIALOGUE["decline"] if p>=threshold else line
            for line,p in zip(lines,scores,strict=True)]
