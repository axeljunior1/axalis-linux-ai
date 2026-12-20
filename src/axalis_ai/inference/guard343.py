"""Vérifications de dialogue et résolution locale des rôles, séparées du réseau."""
import re
from .pointer import clean, PART, WRITE
from .selective import OUTSIDE, screen
from .context import numbers
from ..model.intent342 import render
from ..training.v34 import DIALOGUE


def extract(q):
    items = []
    def mask(m):
        value = next(v for v in m.groups() if v is not None)
        if m.group(4) and value.isdecimal():
            if clean(q[max(0,m.start()-4):m.start()]) in ("sha-","sha "):
                return value
            items.append(("num",value))
            return " num "
        if m.group(4):
            value = value.removesuffix(".")
        items.append(("arg",value))
        return " arg "
    text = " ".join(clean(PART.sub(mask,q)).split())
    return text,[v for k,v in items if k=="arg"],[v for k,v in items if k=="num"]


def grep_args(text,values):
    if len(values)!=2:
        return {}
    scores = []
    start = 0
    for m in re.finditer(r"\barg\b",text):
        before = text[start:m.start()].strip()
        score = 0
        if re.search(r"\b(?:fichier|journal|document|dans|parcours|sur|de|du|examine|pour|depuis)$",before):
            score += 2
        if re.search(r"\b(?:texte|motif|chaine|litteralement|contenant|contient|cherche|sequence|suite|correspondant|figure|comportant)\b.{0,18}$",before):
            score -= 1
        scores.append(score)
        start = m.end()
    if len(scores)!=2:
        return {}
    if scores[0]==scores[1]:
        scores = [int("/" in s) for s in values]
    if scores[0]==scores[1]:
        return {}
    i = int(scores[1]>scores[0])
    return {"p":values[i],"q":values[1-i]}


def resolve(question,key,segments,patterns):
    ask,no = DIALOGUE["clarify"],DIALOGUE["decline"]
    if not all(c.isprintable() for c in question):
        return no
    text,args,nums = extract(numbers(question))
    if re.search('[«»“”"]',text):
        return ask
    safe = re.sub(r"\bsans (?:supprimer|retirer|modifier|ajouter|effacer|reecrire|ecraser)\b","sans",text)
    safe = re.sub(r"\bje copie (?:seulement )?le (?:nom|chemin) (?:a droite|a gauche) du dernier slash\b","",safe)
    if WRITE.search(safe) or OUTSIDE.search(text) or re.search(
            r"\b(?:traduction|archive|zip|corbeille|reecris|enregistre|decompresse|compresse|deplace)\b",text):
        return no
    if re.search(r"\b(?:mots?|lignes?|octets?)\b.{0,28}\b(?:ou|et)\b.{0,16}\b(?:mots?|lignes?|octets?)\b",text):
        return ask
    if re.search(r"\b(?:debut|haut|premieres?)\b.*\b(?:ou|tranche|choisir|hesite|soit|et)\b.*\b(?:fin|bas|dernieres?)\b",text):
        return ask
    if not args:
        decision = screen(question)
        if decision:
            return DIALOGUE[decision[0]]
    if args and re.search(r"chaine|motif|recherch|litteral|filtr|texte exact|texte brut",text):
        if len(args)!=2:
            return ask
        key = "grep"
    if key=="grep":
        return render(patterns[key],grep_args(text,args))
    if key in ("basename","dirname") or re.search(r"slash|barre oblique|dossier parent|chemin parent",text):
        if re.search(r"apres|droite|sans (?:le |les )?(?:dossier|repertoire)|extension|suffixe|nom seul",text):
            key = "basename"
        elif re.search(r"avant|gauche|parent|sans (?:le )?nom|sans (?:le )?dernier|contient|partie (?:dossier|repertoire)",text):
            key = "dirname"
    if args and re.search(r"cache|masque|invisible|(?:fichiers|noms|entrees) (?:en )?point",text):
        exclude = re.search(r"\b(?:sans|sauf|ignore\w*|exclu\w*|ignor\w*|hors|pas|invisibles? seulement|de cote)\b.{0,30}(?:cache|masque|invisible|point)",text)
        key = "ls" if exclude or re.search(r"point invisibles?",text) else "hidden"
    if key in ("sort","unique") and re.search(r"sans toucher aux doublons|repetitions conservees",text):
        key = "sort"
    if key in DIALOGUE:
        return DIALOGUE[key]
    seq = patterns[key]
    if ("@p" in seq)!=bool(args) or len(args)>1:
        return ask
    if "@n" in seq and len(nums)!=1:
        return ask
    selected = dict(segments)
    if args:
        selected["p"] = args[0]
    if nums:
        selected["n"] = nums[0]
    return render(seq,selected)
