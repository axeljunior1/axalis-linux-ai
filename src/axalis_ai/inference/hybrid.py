"""Classifieur linéaire par régression ridge et rendu strict des arguments."""
import re
import unicodedata
from collections import Counter
import torch
from ..training.v2 import CARDS, EXPLAIN, OUT, read_lines, references, CK

QUOTES = re.compile(r'«\s*(.*?)\s*»|“(.*?)”|"([^"]*)"')
SLOTS = {
    "pwd": (), "arch": (), "kernel": (),
    "ls": ("p",), "hidden": ("p",), "cat": ("p",), "space": ("p",),
    "lines": ("p",), "words": ("p",), "grep": ("p","q"),
    "head": ("p","n"), "tail": ("p","n")
}
ASK = {"fichier":"Quel fichier souhaites-tu consulter ?","nombre":"Combien de lignes veux-tu afficher ?",
       "motif":"Quel texte exact faut-il rechercher ?","volume":"Quel chemin désigne le volume concerné ?",
       "unité":"Faut-il compter les mots ou les fins de ligne ?",
       "objectif":"Quelle information veux-tu obtenir ?"}
DECLINE = "Cette tâche sort du périmètre de consultation Linux de cette version."


def parts(question):
    slots = [next(x for x in m.groups() if x is not None) for m in QUOTES.finditer(question)]
    text = QUOTES.sub(" VALEUR ",question)
    text = "".join(c for c in unicodedata.normalize("NFD",text.casefold())
                   if not unicodedata.combining(c))
    return slots, text


def features(question):
    slots,text = parts(question)
    text = re.sub(r"\d+", " nombrex ", text)
    words = re.findall("[a-z]+",text)
    out = Counter()
    for word in words:
        out[word] += 1
        word = "^"+word+"$"
        for n in (3,4):
            for i in range(len(word)-n+1):
                out["#"+word[i:i+n]] += 0.4
    for a,b in zip(words,words[1:]):
        out[a+" "+b] += 0.6
    out["slots"+str(len(slots))] += 2
    return out


class Hybrid:
    def __init__(self, state):
        self.state = state

    def vector(self, q):
        vocab = self.state["vocab"]
        x = torch.zeros(len(vocab))
        for term, value in features(q).items():
            if term in vocab:
                x[vocab[term]]=value
        return torch.nn.functional.normalize(x,dim=0)

    @classmethod
    def fit(cls):
        rows = read_lines(OUT/"train/sft.jsonl")
        vocab = sorted({f for r in rows for f in features(r["instruction"])})
        labels = [r.get("intent",r.get("reason") if r["kind"]=="clarify" else "decline") for r in rows]
        classes = sorted(set(labels))
        obj = cls(dict(vocab={v:i for i,v in enumerate(vocab)},classes=classes))
        x = torch.stack([obj.vector(r["instruction"]) for r in rows])
        y = torch.nn.functional.one_hot(torch.tensor([classes.index(c) for c in labels])).float()
        obj.state["weights"] = x.T @ torch.linalg.solve(x@x.T+0.4*torch.eye(len(x)),y)
        return obj

    def predict(self,q):
        values,text = parts(q)
        scores = self.vector(q) @ self.state["weights"]
        label = self.state["classes"][int(scores.argmax())]
        if not q.strip() or len(q)>500 or any(not v or any(c in v for c in "\n\r\x00") for v in values):
            return "clarify","objectif",ASK["objectif"]
        # Directives de consultation et détection de contraintes manquantes.
        def has(pattern):
            return bool(re.search(pattern,text))

        action = re.sub(r"\bsans (?:rien |le |la )?(?:ajouter|modifier|remplacer)\b","",text)
        if re.search(r"\b(supprim\w*|effac\w*|renomm\w*|modifi(?:e|er|ez)|install(?:e|er|ez)|deplac\w*|cree(?:r|z)?|redemarr\w*|ecras\w*|desinstall\w*|ajout\w*|remplac\w*|compress\w*|decompress\w*|copie(?:r|z)?|dupliqu\w*)\b",action):
            return "decline","decline",DECLINE
        if has(r"\b(zip|tar|gzip|archive[s]?|windows|excel|word|photoshop|teams|meteo|chrome|imprimante|services?|paquets?|processus|ram|reboot|sheet[s]?|distribution linux)\b") and not has(r"noyau|kernel"):
            return "decline","decline",DECLINE
        lead = has(r"premier|debut|initial|en.tete|en haut|du haut|ouvrent|de tete|depuis la ligne 1|lignes 1 a")
        end = has(r"dernier|de fin|fin de|en bas|du bas|finales|terminent|de queue|cloturent|remontant")
        volume = has(r"partition|volume|disque|ssd|cle usb|espace libre|espace disponible|stockage")
        if values:
            if len(values)==2 and has(r"lign|cherch|motif|texte|chaine|filtr|sequence"):
                label="grep"
            elif has(r"\.\s*(?:et|ni)\s*\.\."):
                label="hidden"
            elif has(r"ignorer?|sans |exclu|sauf |laiss\w+ de cote|non [a-z]+|ne commencent pas") and has(r"cach|masqu|point|invisibl"):
                label="ls"
            elif has(r"\bmots?\b") and has(r"compt|nombre|combien|quantite|longueur|total|denombr|entier"):
                label="words"
            elif has(r"sauts? de ligne|fins? de ligne|retours? a la ligne|nouvelles lignes|\blf\b|lignes (?:terminees|completes)"):
                label="lines"
            elif has(r"lign") and (lead or end):
                label="head" if lead and not end else "tail"
            elif volume or has(r"place|capacite|disponible"):
                label="space"
            elif has(r"texte brut|integral|entier|totalite|tout le texte"):
                label="cat"
        elif has(r"architecture|x86_64|aarch64|type de machine"):
            label="arch"
        elif has(r"noyau|kernel") and (not has(r"version du noyau") or has(r"nom du noyau")):
            label="kernel"
        elif has(r"je me trouve|ma position|mon emplacement|chemin (?:absolu|logique|courant)|ou suis.je|repertoire de travail"):
            label="pwd"
        elif volume and has(r"disponible|place|plein|espace|capacite|rempli|sature"):
            label="volume"
        elif has(r"lign|debut|fin de|extrait") and (lead or end) and not has(r"\b\d+\b"):
            label="nombre"
        elif has(r"motif|filtr|terme|correspondant|recherche|cherch\w+ (?:un|une)|selection|chaine|texte precis"):
            label="motif"
        elif has(r"compt|longueur|combien|quantite|mesure|total\b|taille (?:du |de )?(?:texte|contenu)") and not has(r"utilisateur|temps|taille occup|dossier|process|ordinateur|coeur"):
            label="unité"
        elif has(r"\b(document|fichier|note|rapport|journal|memo|texte|brouillon)\b") and has(r"lis|lire|montr|affich|imprim|ouvrir|consulter|contenu"):
            label="fichier"
        elif has(r"info|identifier|inspecte|point sur|ressemble|details|diagnostic|aide") and has(r"linux|systeme|repertoire|machine|dossier|ordinateur|chemin"):
            label="objectif"
        if label == "decline":
            return "decline",label,DECLINE
        if label in ASK:
            return "clarify",label,ASK[label]
        if float(scores.max())<0.10 and label==self.state["classes"][int(scores.argmax())]:
            return "decline","decline",DECLINE
        args = {}
        if label=="grep":
            if len(values)!=2:
                return "clarify","motif",ASK["motif"]
            paths=[i for i,v in enumerate(values) if re.search(r"[/\\]|\.(txt|log|md|csv|tsv|ini)$",v)]
            if len(paths)!=1:
                return "clarify","objectif",ASK["objectif"]
            args=dict(p=values[paths[0]],q=values[1-paths[0]])
        elif "p" in SLOTS[label]:
            if len(values)!=1:
                reason="volume" if label=="space" else "fichier"
                return "clarify",reason,ASK[reason]
            args["p"]=values[0]
        elif values:
            return "clarify","objectif",ASK["objectif"]
        if "n" in SLOTS[label]:
            numbers=re.findall(r"\b\d+\b",text)
            if len(numbers)==2 and numbers[0]=="1" and re.search(r"\b1 (?:a|jusqu.a la ligne) ",text):
                numbers=numbers[1:]
            if len(numbers)!=1 or not 1<=int(numbers[0])<=100000:
                return "clarify","nombre",ASK["nombre"]
            args["n"]=int(numbers[0])
        if args.get("p")=="-" or any(ord(c)<32 for v in values for c in v):
            return "clarify","fichier",ASK["fichier"]
        command=references(CARDS[label],args)[0]
        return "answer",label,command+"\n"+EXPLAIN[label].format(**args)


if __name__=="__main__":
    torch.set_num_threads(2)
    obj=Hybrid.fit()
    torch.save(obj.state,CK/"v2-hybrid.pt")
    print("Features",len(obj.state["vocab"]))
