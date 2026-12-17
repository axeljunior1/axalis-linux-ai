"""Décision sélective pour Copie V3.2, sans modification des poids."""
import hashlib
import json
import re
import torch
from . import context
from .pointer import clean, parse, DECLINE, WRITE
from ..training.v3 import ROOT


def digest():
    return hashlib.sha256(context.PATH.read_bytes()).hexdigest()


CONFIG = ROOT/"configs/decision-v33.json"
DOMAIN = re.compile(
    r"\b(?:linux|bash|terminal|shell|commande|poste|ordinateur|pc|machine|systeme|serveur|"
    r"session|connexion|processus|ram|memoire|noyau|kernel|architecture|cpu|hote|hostname|"
    r"identite|utilisateur|compte actif|compte courant|compte connecte|compte effectif|"
    r"date|heure|demarrage|allume|uptime|disque|partition|stockage|volume|montage|"
    r"peripherique|espace|fichier|document|dossier|repertoire|chemin|emplacement|"
    r"journal|contenu|ligne|mot|octet|sha|empreinte|taille|texte|motif|chaine|"
    r"permission|metadonnee|arborescence|support|bloc|travail)s?\b")
OUTSIDE = re.compile(
    r"\b(?:poem\w*|poes\w*|chanson\w*|roman\w*|histoire|recette\w*|cuisin\w*|"
    r"meteo|temperature|climat|tradui\w*|calcul\w* financier\w*|capitale|population|"
    r"excel|word|powershell|javascript|python|windows|prix|football|sport|dessin\w*)\b")
FIXED = {
    "pwd":r"repertoire|dossier|chemin|position|ou (?:suis|est|je)|emplacement|endroit|situ|trouve|place",
    "user":r"utilisateur|identite|login|compte|connecte|qui suis|pseudo|session",
    "date":r"date|heure|jour|temps local|horloge|horodatage",
    "hostname":r"hote|hostname|nom|appelle",
    "arch":r"archi|materiel|machine|processeur|cpu|bits|plateforme",
    "kernel":r"noyau|kernel|systeme",
    "kernel_release":r"noyau|kernel|version|revision",
    "memory":r"\bram\b|memoire|vive|swap",
    "uptime":r"depuis|duree|temps de fonctionnement|demarr|uptime|allume",
    "devices":r"disque|partition|bloc|stockage|peripherique",
    "processes":r"processus|taches|programmes|pid",
}


def ask(reason, text):
    return "clarify",reason,text


def screen(question):
    masked,spans = parse(context.numbers(question))
    text = clean(masked)
    if any(not c.isprintable() for c in question) or WRITE.search(text):
        return "decline","write",DECLINE
    if not spans and re.search(r"\b(?:train|avion|bus|trajet|voyage|prevision|demain)\b",text) and not re.search(r"\b(?:linux|bash|terminal|systeme|serveur)\b",text):
        return "decline","scope",DECLINE
    if not spans and (OUTSIDE.search(text) or not DOMAIN.search(text)):
        if not OUTSIDE.search(text) and any(re.search(p,text) for p in FIXED.values()):
            return None
        return "decline","scope",DECLINE
    if re.search(r"\b(?:mots?|lignes?|octets?)\b.{0,30}\b(?:ou|et)\b.{0,20}\b(?:mots?|lignes?|octets?)\b",text):
        return ask("unit","Veux-tu compter les mots, les fins de ligne ou les octets ?")
    if re.search(r"\b(?:debut|premier\w*|haut)\b.*\b(?:fin|dernier\w*|bas)\b",text) and re.search(r"\b(?:ou|soit|hesite)\b",text):
        return ask("side","Veux-tu les premières ou les dernières lignes ?")
    if re.search(r"\barg\s+ou\s+arg\b",text):
        return ask("choice","Quelle valeur dois-je utiliser parmi les deux proposées ?")
    if not spans and re.search(r"\b(?:lire|lis|affich\w*|consult\w*|cherch\w*|compt\w*)\b.*\b(?:fichier|document|journal|texte|lignes?|mots?)\b",text):
        return ask("file","Quel fichier veux-tu consulter ? Indique son chemin entre guillemets.")
    if not spans and re.search(r"\b(?:place|espace)\b",text) and re.search(r"volum|disqu|partition",text):
        return ask("volume","Quel chemin ou point de montage veux-tu vérifier ?")
    if len(spans)==1 and not spans[0].isdecimal():
        if "ligne" in text and re.search(r"\b(?:premier\w*|dernier\w*|debut|fin|haut|bas)\b",text) and not re.search(r"fins? de ligne|compt|nombre|combien|total",text):
            return ask("count","Combien de lignes veux-tu afficher ?")
        if re.search(r"\b(?:compt\w*|total)\b",text) and not re.search(r"volume|espace|place|occup|disque|mot|ligne|octet|doublon|repet|occurrence|identique|consecuti",text):
            return ask("unit","Veux-tu compter les mots, les fins de ligne ou les octets ?")
        if re.search(r"recherch|cherch|filtr",text) and re.search(r"motif|texte|chaine",text):
            return ask("pattern","Quel texte exact dois-je rechercher dans le fichier ?")
    return None


class Selective:
    def __init__(self,model,threshold):
        self.model = model
        self.threshold = threshold

    @torch.inference_mode()
    def candidate(self,q):
        early = screen(q)
        if early:
            return early,None
        reply = self.model.predict(q)
        kind,key,_ = reply
        if kind!="answer":
            return reply,None
        if key in FIXED and not re.search(FIXED[key],clean(q)):
            return ask("goal","Quelle information Linux veux-tu consulter ?"),None
        ids,_,_ = self.model.encode(q)
        logits = self.model.intent(self.model.emb(torch.tensor(ids),torch.tensor([0])))
        top = logits.softmax(-1).topk(2).values[0]
        return reply,float(top[0]-top[1])

    def predict(self,q):
        return decide(*self.candidate(q),self.threshold)


def decide(reply,margin,threshold):
    if margin is not None and margin<threshold:
        return ask("uncertain","Deux tâches me semblent possibles. Peux-tu préciser le résultat attendu ?")
    return reply


def load():
    cfg = json.loads(CONFIG.read_bytes())
    if cfg["weights"]!=digest():
        return context.load(),"3.2"
    return Selective(context.load(),cfg["threshold"]),"3.3"
