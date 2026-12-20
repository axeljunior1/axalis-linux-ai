"""Décomposition expérimentale. Le détecteur voit toujours la phrase originale."""
import re
import torch
from .v347 import Assistant as Previous
from .pointer import clean, parse
from .selective import OUTSIDE
from ..model.detector347 import ACTION
from ..model.intent342 import render
from ..training.v34 import DIALOGUE

ASK,NO = DIALOGUE["clarify"],DIALOGUE["decline"]
NEG = re.compile(r"\b(?:sans|ne|n|ni|evite|evitant)\b(?:\W+(?:le|la|les|l|y|en|de|d|rien)){0,3}\W*$")
END = re.compile(r"\b(?:mais|puis|ensuite|et|avant|apres)\b|[,;.!?]")
READ = re.compile(r"\b(?:affich\w*|lis|lire|montr\w*|compte\w*|liste\w*|tri\w*|donne\w*|consult\w*)\b")


def analyse(q):
    masked,args = parse(q)
    text = " ".join(clean(masked).split())
    if re.search(r'[«»“”"]',text):
        return None,None
    if OUTSIDE.search(text):
        return None,None
    spans = []
    positive = False
    for m in re.finditer(r"\b\w+\b",text):
        word = m.group()
        if not ACTION.fullmatch(word) and word not in ("toucher","touche"):
            continue
        left,right = text[:m.start()],text[m.end():]
        if word.startswith(("enregistrement","changement","modification")):
            continue
        if word=="vides" or (word=="vide" and re.search(r"\b(?:lignes?|meme)\s+$",left)):
            continue
        if word.startswith(("supprim","effac")) and re.search(r"\b(?:doublons|repetitions|doubles)\s+$",left):
            continue
        if word.startswith(("supprim","effac")) and re.match(r"\s+(?:les |des )?(?:doublons|repetitions)\b",right):
            continue
        neg = NEG.search(left)
        if not neg:
            positive = True
            continue
        if re.match(r"(?:ne|n)\b",neg.group()) and not re.match(r"\s+(?:surtout )?(?:pas|plus|rien)\b",right):
            return NO,None
        stop = re.search(END.pattern+"|"+READ.pattern,right)
        spans.append((neg.start(),m.end()+(stop.start() if stop else len(right))))
    if positive and (spans or re.search(r"\b(?:puis|ensuite|avant|apres|et|mais)\b",text)):
        return NO,None
    if not spans:
        return None,None
    if (len(args)!=1 or args[0].isdecimal() or not args[0].isprintable()
            or not all(c.isprintable() for c in q)):
        return ASK,None
    kept = []
    pos = 0
    for start,end in spans:
        if start>=pos:
            kept.append(text[pos:start])
        pos = max(pos,end)
    text = " ".join(kept+[text[pos:]])
    text = re.sub(r"\barg\b"," ",text)
    text = re.sub(r"\b(?:mais|et)\s*$","",text.strip(" ,.;!?"))
    if not text.strip() or re.search(r'[«»“”"]',text):
        return ASK,None
    return " ".join(text.split()),args[0]


def intent(text):
    """Limiter les corrections aux lectures explicites avec un seul chemin."""
    keys = set()
    if re.search(r"\b(?:sha[- ]?256|empreinte)\b",text):
        keys.add("hash")
    if "metadonnees" in text:
        keys.add("stat")
    if re.search(r"\b(?:compt\w*|nombre|combien|total)\b",text):
        for unit,key in (("mots?","words"),("octets?","bytes"),("lignes?","lines")):
            if re.search(r"\b"+unit+r"\b",text):
                keys.add(key)
    if re.search(r"\b(?:tri|trie|trier|triees|tries|classe|classer)\b",text):
        unique = re.search(r"sans (?:les )?doublons|dedoublonn|(?:supprim|retir|elimin)\w* (?:les )?doublons",text)
        keys.add("unique" if unique else "sort")
    if re.search(r"\b(?:liste|lister|entrees)\b",text) and "metadonnees" not in text:
        hidden = re.search(r"cache|masque|invisible",text)
        exclude = re.search(r"(?:sans|sauf|pas|hors)\b.{0,25}(?:cache|masque|invisible)",text)
        keys.add("hidden" if hidden and not exclude else "ls")
    if "numero" in text:
        keys.add("cat" if re.search(r"sans (?:les )?numero",text) else "numbered")
    if not keys and re.search(r"\b(?:affiche le document|contenu|lis|lire|integral|entier|texte complet)\b",text):
        keys.add("cat")
    if len(keys)>1:
        return "clarify"
    return next(iter(keys),None)


class Assistant(Previous):
    def variants(self,questions):
        original = super().predict(questions)
        split,assisted = original.copy(),original.copy()
        changes = []
        for i,q in enumerate(questions):
            text,path = analyse(q)
            if text is None:
                continue
            if text in (NO,ASK):
                if original[i]!=NO:
                    assisted[i] = text
                continue
            if self.detector.scores([q])[0]>=self.threshold:
                continue
            changes.append((i,text,path))
        if changes:
            keys = self.base.classify([text+' "'+path+'"' for _,text,path in changes])
            for (i,text,path),key in zip(changes,keys,strict=True):
                def answer(k):
                    if k in DIALOGUE:
                        return DIALOGUE[k]
                    seq = self.base.patterns[k]
                    return render(seq,{"p":path}) if "@p" in seq else ASK
                split[i] = answer(key)
                assisted[i] = answer(intent(text) or key)
        return original,split,assisted

    def predict(self,questions):
        return self.variants(questions)[2]


if __name__=="__main__":
    torch.set_num_threads(2)
    print(Assistant().predict([input("Question Linux > ")])[0])
