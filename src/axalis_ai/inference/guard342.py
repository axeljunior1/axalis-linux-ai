"""Filtre optionnel mesuré séparément de la prédiction du réseau."""
import re
from ..training.v34 import DIALOGUE
from .pointer import clean, parse
from .selective import screen, OUTSIDE


def filter_line(question,line):
    # Ne pas confondre « sans supprimer les doublons » et une demande de suppression.
    masked,_ = parse(question)
    text = clean(masked)
    if OUTSIDE.search(text) or re.search(r"\b(?:reecris|ecrase|archive|zip|decompress\w*|traduction|corbeille)\b",text):
        return DIALOGUE["decline"]
    safe = re.sub(r"\bsans (?:supprimer|effacer|modifier|reecrire|ecraser)\b","sans",text)
    if re.search(r"\b(?:debut|haut|premieres?)\b.*\b(?:ou|et)\b.*\b(?:fin|bas|dernieres?)\b",safe):
        return DIALOGUE["clarify"]
    decision = screen(question)
    if decision and decision[1]=="write" and safe!=text:
        from .pointer import WRITE
        if not WRITE.search(safe):
            return line
    if decision:
        return DIALOGUE[decision[0]]
    return line
