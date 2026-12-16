"""V2 : matérialisation séparée du train et contrôle des fuites."""
import json
from collections import Counter
from ..evaluation.protocol import BASE, LOCK, audit, references, report
from .prepare import ROOT, encode, read_lines, sha

OUT = ROOT/"data/processed/v2"
NAMES = ("suivi été.log|ventes.csv|carnet.txt|bilan de mai.md|-notes.txt|mes photos.txt|"
         "données.tsv|lundi.log|l'été.txt|récap.txt|essai final.txt|partie 2.csv|journal.log|"
         "résumé.md|cahier du soir.txt|activités.txt|exemple.csv|configuration.ini|achats.txt|"
         "sortie.log|impressions.txt|travail.log|début.txt|mes idées.txt|mesures.csv|"
         "chapitre 4.txt|archives.txt|mardi.log|-rapport.log|synthèse.md|fin.txt|"
         "extrait du jour.log|livres.txt|étude.csv|vacances.txt|programme.txt|photos.md|"
         "logs du matin.txt|tâches.txt|aide.txt").split("|")
PATTERNS = ["erreur", "a.b", "-OK", "A+B", "fin du mois", "[INFO]", "été", "x*y", "l'avis", "id:42"]
EXPLAIN = {
    "pwd": "Affiche le chemin logique du répertoire de travail.",
    "ls": "Liste les entrées visibles du dossier sans parcourir les sous-dossiers.",
    "hidden": "Inclut les entrées cachées et ignore . et ..",
    "cat": "Affiche le contenu intégral du fichier sans le modifier.",
    "head": "Affiche les {n} premières lignes du fichier sans le modifier.",
    "tail": "Affiche les {n} dernières lignes du fichier sans le modifier.",
    "lines": "Compte les fins de ligne et affiche seulement le nombre.",
    "words": "Compte les mots et affiche seulement le nombre.",
    "grep": "Affiche les lignes contenant le texte littéral en respectant la casse.",
    "kernel": "Affiche le nom du noyau sans son numéro de version.",
    "arch": "Indique l’architecture de la machine rapportée par le noyau.",
    "space": "La colonne disponible indique la place libre du volume en unités lisibles."
}


def records(file):
    for line in (BASE/file).read_text(encoding="utf-8").splitlines():
        yield line.split("|")


def generate():
    cards = {c["id"]: c for c in json.loads((BASE/"catalog.json").read_text(encoding="utf-8"))}
    for file in ("variable.txt", "fixed.txt"):
        for intent, *questions in records(file):
            for i, template in enumerate(questions):
                for v in range(4 if file == "variable.txt" else 1):
                    j = 4*i+v
                    p = NAMES[j] if file == "variable.txt" else ""
                    if intent in ("ls", "hidden", "space"):
                        p = ["./", "Documents/", "/tmp/", "/mnt/"][v]+p.rsplit(".", 1)[0]
                    vals = dict(p=p, n=2+(j*7+5)%39, q=PATTERNS[(i+3*v)%10])
                    args = {k:x for k,x in vals.items() if "{"+k+"}" in template}
                    question = template.format(**args)
                    cmd = references(cards[intent], args)[0]
                    explanation = EXPLAIN[intent].format(**args)
                    yield dict(kind="context" if args else "rephrase", intent=intent, args=args,
                               instruction=question, command=cmd, explanation=explanation,
                               response=cmd+"\n"+explanation, group=f"atelier-{intent}-{i}")
    for kind, reason, response, *questions in records("dialogue.txt"):
        for question in questions:
            yield dict(kind=kind, reason=reason, instruction=question, response=response,
                       group=f"atelier-{kind}-{reason}")


def run():
    if report() != json.loads(LOCK.read_text(encoding="utf-8")):
        raise ValueError("Évaluation modifiée")
    train = [dict(r, id=f"v2-{i:04}", source="axalis-v2-train") for i,r in enumerate(generate(), 1)]
    counts = Counter(r.get("intent",r["kind"]) for r in train)
    if counts != Counter({k:40 for k in EXPLAIN} | {"clarify":60,"decline":60}):
        raise ValueError(counts)
    splits = {s:read_lines(BASE/(s+".jsonl")) for s in ("test","validation")}
    splits["train"] = train
    stats = audit(json.loads((BASE/"catalog.json").read_text(encoding="utf-8")), splits)
    if stats["near_pairs"]:
        index = {r["id"]:r["instruction"] for rows in splits.values() for r in rows}
        for a,b in stats["near_pairs"]:
            print(a,index[a],b,index[b])
        raise ValueError("Revoir les formulations")
    files = {"sft.jsonl":"".join(encode(r)+"\n" for r in train),
             "pretrain.txt":"\n\n".join(r["instruction"]+"\n"+r["response"] for r in train)+"\n"}
    target = OUT/"train"
    target.mkdir(parents=True, exist_ok=True)
    stats["hashes"] = {}
    for name, text in files.items():
        (target/name).write_bytes(text.encode())
        stats["hashes"][name] = sha(text.encode())
    stats["intents"] = dict(counts)
    stats["pretrain_bytes"] = len(files["pretrain.txt"].encode())
    (ROOT/"reports/corpus-v2.json").write_text(json.dumps(stats,indent=2)+"\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    run()
