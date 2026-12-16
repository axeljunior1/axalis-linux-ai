"""Audit du protocole v2. Aucune exécution des commandes du corpus."""
import json
import re
import shlex
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from ..data.prepare import ROOT, read_lines, sha

BASE = ROOT/"data/v2"
LOCK = ROOT/"reports/protocol-v2.json"


def normalize(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return " ".join(re.findall(r"\w+", text))


def references(card, args):
    fields = set(re.findall(r"{(\w+)}", card["canonical"]))
    if fields != set(args):
        raise ValueError("Arguments inattendus")
    if "n" in args and (type(args["n"]) is not int or args["n"] < 1):
        raise ValueError("Nombre invalide")
    values = {k: shlex.quote(str(v)) for k, v in args.items()}
    return [card[key].format(**values) for key in ("canonical", "alternative")]


def audit(catalog, splits):
    cards = {c["id"]: c for c in catalog}
    if len(cards) != 12 or len(catalog) != 12:
        raise ValueError("Catalogue incomplet")
    seen, groups, texts = set(), {}, {}
    counts = {}
    for split, rows in splits.items():
        labels = Counter()
        for row in rows:
            text = normalize(row["instruction"])
            if not text or text in seen or row["id"] in texts:
                raise ValueError("Doublon")
            seen.add(text)
            texts[row["id"]] = (split, text)
            kind = row["kind"]
            labels[kind] += 1
            if kind in ("clarify", "decline"):
                if not row.get("reason") or "command" in row or "args" in row:
                    raise ValueError("Cas sans commande incorrect")
            else:
                if kind not in ("context", "rephrase"):
                    raise ValueError("Catégorie inconnue")
                card = cards[row["intent"]]
                references(card, row["args"])
                for key, value in row["args"].items():
                    marker = str(value) if key == "n" else "« "+str(value)+" »"
                    if marker not in row["instruction"]:
                        raise ValueError(row["id"])
            if groups.setdefault(row["group"], split) != split:
                raise ValueError("Scénario partagé")
        counts[split] = dict(labels)
        if split in ("test", "validation"):
            n, m = (10, 30) if split == "test" else (6, 24)
            by_intent = Counter(r["intent"] for r in rows if "intent" in r)
            if (by_intent != Counter({k:n for k in cards}) or labels["clarify"] != m
                    or labels["decline"] != m or len(rows) != n*12+2*m):
                raise ValueError("Répartition incorrecte")
            if split == "test" and (labels["context"], labels["rephrase"]) != (60, 60):
                raise ValueError("Strates incorrectes")
    pairs = []
    items = list(texts.items())
    for i, (a, (sa, x)) in enumerate(items):
        for b, (sb, y) in items[:i]:
            if sa == sb:
                continue
            ratio = SequenceMatcher(None, x, y, autojunk=False)
            if ratio.quick_ratio() >= .80 and ratio.ratio() >= .80:
                pairs.append([a, b])
    return dict(counts=counts, near_pairs=pairs)


def report():
    files = [BASE/f for f in ("catalog.json", "test.jsonl", "validation.jsonl")]
    stats = audit(json.loads(files[0].read_text(encoding="utf-8")),
                  {p.stem: read_lines(p) for p in files[1:]})
    stats["sha256"] = {p.name: sha(p.read_text(encoding="utf-8").encode()) for p in files}
    return stats


if __name__ == "__main__":
    result = report()
    print(result)
    if result["near_pairs"]:
        raise ValueError("Questions proches à revoir")
    if LOCK.exists() and json.loads(LOCK.read_text(encoding="utf-8")) != result:
        raise ValueError("Protocole modifié")
