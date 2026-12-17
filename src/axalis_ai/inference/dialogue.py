"""V2.1 : routage de consultation avec repli sur le classifieur V2."""
import re
from difflib import get_close_matches
from .hybrid import Hybrid, ASK, DECLINE, CARDS, EXPLAIN, references, parts

EXTRA = {
    "user": ("whoami", "Affiche le nom de l’utilisateur effectif du processus."),
    "memory": ("free -h", "Affiche la mémoire en unités lisibles. Regarde la colonne available."),
    "uptime": ("uptime -p", "Indique depuis combien de temps le système fonctionne."),
    "hostname": ("hostname", "Affiche le nom d’hôte actuel."),
    "date": ("date", "Affiche la date, l’heure et le fuseau locaux."),
    "kernel_release": ("uname -r", "Affiche la version du noyau en cours."),
    "devices": ("lsblk", "Liste les périphériques de stockage par blocs et leurs partitions."),
    "processes": ("ps -ef", "Affiche les processus de tous les utilisateurs avec leurs identifiants."),
}
NUMBERS = "zero un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt".split()
LEXICON = ("premieres derniers dernieres lignes dossier fichiers fichier architecture "
           "partition repertoire contenu affiche position noyau kernel disque document "
           "litterale cherche cachees disponibles memoire processus utilisateur").split()
QUOTED = re.compile(r'''«\s*([^»]+?)\s*»|“([^”]+)”|"([^"]+)"|(?<!\w)'([^']+)' ''',re.X)
BARE = re.compile(r"(?<![\w./])(?:(?:/|\./|\.\./|[-\w]+/)[\w./+-]*|[-\w]+\.[\w.-]+)(?=$|[\s,;?!])")
WRITE = re.compile(r"\b(?:telecharg\w*|supprim\w*|effac\w*|renomm\w*|deplac\w*|ecras\w*|chang\w* le nom|"
                   r"modifi\w*|remplac\w*|dupliqu\w*|ajout\w*|desinstall\w*|install(?:e|er|ez)|"
                   r"creer?|vide[r]?|redemarr\w*|arrete\w*|etein\w*|mise a (?:jour|niveau)|"
                   r"compress\w*|decompress\w*|chmod|chown|sudo|rm|kill|format(?:e|er)|"
                   r"ecris dans (?!le terminal)|monte|change\w* (?:les|la|mon)|copie(?:r|z)?(?! (?:le )?chemin))\b")


def extract(q):
    args=[]
    def quoted(m):
        args.append(next(v for v in m.groups() if v is not None))
        return " VALEUR "
    def bare(m):
        args.append(m[0].removesuffix("."))
        return " VALEUR "
    masked=BARE.sub(bare,QUOTED.sub(quoted,q))
    def fix(m):
        word=m[0]
        if len(word)<5 or word in LEXICON or word in {"recherche","positionne","derniere","premiere","dernier","disques","partitions","fichiers","dossiers","disponible"}:
            return word
        return next(iter(get_close_matches(word,LEXICON,n=1,cutoff=.86)),word)
    return args,re.sub("[a-z]+",fix,parts(masked)[1])


def ask(reason):
    return "clarify",reason,ASK[reason]


def decline():
    return "decline","decline",DECLINE


def answer(label,**args):
    if label in EXTRA:
        cmd, explanation=EXTRA[label]
    else:
        cmd=references(CARDS[label],args)[0]
        explanation=EXPLAIN[label].format(**args)
    return "answer",label,cmd+"\n"+explanation


class Dialogue(Hybrid):
    def predict(self,q):
        if not q.strip() or len(q)>500 or any(not c.isprintable() and c!="\u00a0" for c in q):
            return ask("objectif")
        args,t=extract(q)
        def has(expr):
            return re.search(expr,t) is not None
        action=re.sub(r"\bsans (?:le |la |rien )?(?:modifier|supprimer|ajouter|remplacer|effacer|changer)\b","",t)
        if any(v.endswith((".tar",".tar.gz",".zip",".gz",".7z")) for v in args):
            return decline()
        if WRITE.search(action.replace("j’ai cree","").replace("j'ai cree","")) or has(r"\b(?:zip|tar|gzip|archives?|windows|excel|meteo|mot de passe|tradu\w*|"
                                       r"temperature|capture|dessin\w*|fonction de tri|(?<!en )services?|paquets?|"
                                       r"imprimante|formule|telephone|logiciel|python|powershell|sql|navigateur)\b"):
            return decline()
        if any(c in t for c in '«»“”";|&><\x60$') or len(args)>2:
            return ask("objectif")
        if any(v in ("-","") or v.strip()!=v for v in args):
            return ask("fichier")
        if args and not QUOTED.search(q) and has(r"\b(?:fichier|document|journal|dossier|repertoire)\s+(?!nomme |appele |est |de |du |sur |dans |a |valeur\b)[\w-]+\s+valeur\b"):
            return "clarify","fichier","Quel est le nom complet ? Mets le chemin entre guillemets, par exemple « mon rapport.txt »."
        lead=has(r"premier|debut|initial|en.tete|du haut|le haut|en haut|ouvrent|de tete")
        end=has(r"dernier|de fin|fin de|en bas|le bas|du bas|finales|terminent|de queue|cloturent|remontant")
        volume=has(r"partition|volume|disque|ssd|cle usb|espace |stockage|place (?:libre|restante)")
        if has(r"du debut (?:jusqu.)?a la fin") and len(args)==1:
            return answer("cat",p=args[0])
        if (lead and end) or has(r" ou (?:voir|les fichiers|la fin|le debut|afficher)"):
            return ask("objectif")
        if has(r"\b(?:tuer|terminer|fermer|stopper|bloquer|relancer|purger|enlever|retirer|envoi\w* (?:un |le )?signal|reinitialiser)\b"):
            return decline()
        if has(r"processus") and has(r"utilisateur|proprietaire|appartient"):
            return "clarify","objectif","Parles-tu de ton utilisateur actuel ou du propriétaire d’un processus particulier ?"
        if has(r"processus") and not args:
            return answer("processes")
        if has(r"disques|peripheriques|partitions") and not args and not has(r"espace|libre|place|capacite"):
            return answer("devices")
        if volume or has(r"reste.*place|capacite.*libre|(?:capacites?|disponible) du systeme de fichiers"):
            return answer("space",p=args[0]) if len(args)==1 else ask("volume")
        if not args:
            for label,pat in (
                ("user",r"utilisateur (?:effectif|actuel)|nom (?:de (?:mon |l.)?|d.)utilisateur|qui suis.je|sous quel compte|mon identite"),
                ("memory",r"\bram\b|memoire (?:vive|disponible|libre|restante)|reste.*memoire"),
                ("uptime",r"uptime|depuis (?:quand|combien de temps)|derniers? demarrage|temps de fonctionnement"),
                ("hostname",r"hostname|nom d.hote|nom (?:de (?:mon |la |l.)|du )(?:ordinateur|machine|pc|serveur)"),
                ("date",r"date (?:et|actuelle)|heure (?:et|locale)|heure.*date"),
                ("arch",r"architectur|x86_64|aarch64|type (?:materiel|de machine)"),
                ("kernel",r"\b(?:noyau|kernel)\b"),
                ("pwd",r"je me trouve|position|ma position|mon emplacement|chemin dans mon invite|chemin.*(?:actif|dossier|repertoire|logique|courant)|ou suis.je|repertoire de travail|quel dossier|shell travaille|dossier courant|ou je suis|ou je travaille|ou je me situe|ou se situe|je me situe|ou.*terminal.*dossier")):
                if has(pat):
                    if label=="kernel" and has(r"version|release|revision") and not has(r"sans|nom du|uniquement le nom"):
                        label="kernel_release"
                    return answer(label)
        number=has(r"combien|compt|denombr|total|nombre|quantite|mesurer|entier pour|\bnb\b|decompte")
        if has(r"motif|filtr|regex|litteral|chaine|correspondant|terme a trouver|expression fixe|mon terme|texte voulu|recherche fixe") or len(args)==2:
            if len(args)<2:
                return ask("motif" if args else "fichier")
            paths=[i for i,v in enumerate(args) if "/" in v or re.search(r"\.(?:txt|csv|tsv|log|md|ini|json|conf|py|sh)$",v,re.I)]
            if len(paths)!=1 or not has(r"cherch|lign|motif|filtr|regex|litteral|chaine|texte|terme"):
                return ask("objectif")
            i=paths[0]
            return answer("grep",p=args[i],q=args[1-i])
        if (lead or end) and not has(r"fins? de lignes?|sauts? de lignes?") and has(r"ligne|extrait|apercu|haut|bas|debut|fin de"):
            if not args:
                return ask("fichier")
            nums=[int(n) for n in re.findall(r"\b[0-9]+\b",t)]
            if not nums:
                nums=[i for i,w in enumerate(NUMBERS) if i>=2 and re.search(r"\b"+w+r"\b",t)]
                if has(r"\bune (?:premiere |derniere )?ligne\b"):
                    nums=[1]
            if len(nums)!=1 or not 1<=nums[0]<=100000:
                return ask("nombre")
            return answer("head" if lead else "tail",p=args[0],n=nums[0])
        if number and has(r"\bmots?\b|\blignes?\b|\blf\b"):
            if not args:
                return ask("fichier")
            return answer("words" if has(r"\bmots?\b") else "lines",p=args[0])
        if args and has(r"longueur|compt|mesure|total\b|combien|taille du contenu") and not has(r"\bmots?\b|ligne"):
            return ask("unité")
        if args and has(r"sauf .*point|sans inclure .*invisibles|sans \. ni \.\."):
            return answer("hidden" if has(r"sans \. ni \.\.") else "ls",p=args[0])
        if has(r"liste|inventaire|visible|masqu|cach|fichiers point|premier niveau|repertoire|contenu (?:ordinaire )?du dossier|sans descendre"):
            if has(r"inspecte|examine|diagnostic|aide") and not args:
                return ask("objectif")
            hidden=has(r"cach|masqu|invisible|fichiers point|commencent par un point|tous les noms|complet") and not has(r"(?:sans|sauf|excluant|hors|non|ignore) (?:les )?(?:fichiers |elements |entrees |noms )?(?:cach|masqu|point)")
            if has(r"list|affich|contenu|montre|visibl|masqu|invent|trouve|nom|cach"):
                return answer("hidden" if hidden else "ls",p=args[0] if args else ".")
        if has(r"affich|contient|voir|lis\b|lire|montr|contenu|consult|parcourir|ecran|chaque ligne|tout le texte|fais voir") and (args or has(r"fichier|document|texte|journal|rapport|note|contenu|memo")):
            return answer("cat",p=args[0]) if args else ask("fichier")
        if has(r"info|aide|diagnostic|identifier|examine|details|inspecte|verifi") and has(r"environnement|pc|systeme|linux|dossier|repertoire|machine"):
            return ask("objectif")
        if has(r"qu.il y a ici"):
            return ask("objectif")
        # Le classifieur V2 peut suggérer une précision, jamais un chemin inventé.
        kind,label,text=super().predict(q)
        if kind=="answer" and args and label in ("head","tail","cat","lines","words","ls","hidden","grep","space"):
            return kind,label,text
        if kind=="clarify" and has(r"fichier|texte|chemin|ligne|dossier|repertoire|volume|motif"):
            return kind,label,text
        return decline()
