"""Construction déterministe sans réseau ni entraînement."""
import hashlib
import json
import re
import shlex
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from .sources import BASE, ROOT
from ..v2 import records, EXPLAIN, PATTERNS
from ...inference.dialogue import EXTRA
from ...tokenizer.v2 import tokenizer, VOCAB2

OUT = ROOT / "data/processed/v25"
REPORT = ROOT / "reports/corpus-v25.json"
SETS = ("train", "validation", "test")
FOLDERS = "notes cours stage photos calcul été bilans client mesures projet support -exports revue labo".split()
FILES = "janvier.txt|mars.csv|bilan final.md|liste.tsv|l'avis.log|essais.txt|données.csv|rapport.md|sortie.log|prévisions.txt|semaine 3.csv|index.txt|article.md|budget.csv|réunion.txt|plan.txt|journal.log|résumé.md|inventaire.txt|étape 1.log|contrôle.csv".split("|")
DIRS = {"ls", "hidden", "space", "usage"}


def table(name):
    lines = (BASE/name).read_text(encoding="utf8").splitlines()
    return {key: values for key, *values in (line.split("|") for line in lines)}


def catalog():
    cards = json.loads((BASE.parent/"v2/catalog.json").read_text(encoding="utf8"))
    formulas = {c["id"]: (c["canonical"], EXPLAIN[c["id"]]) for c in cards}
    formulas.update(EXTRA)
    variable = table("supplement.txt")
    for key, *questions in records("variable.txt"):
        variable[key] = [q.replace("« {p} »", "{p}").replace("« {q} »", "{q}")
                         for q in questions] + variable[key]
    for key, (cmd, explanation, *questions) in table("tasks.txt").items():
        formulas[key] = cmd, explanation
        variable[key] = questions
    if len(formulas) != 30 or any(len(v) != 16 for v in variable.values()):
        raise ValueError("Catalogue incomplet")
    return formulas, variable


def generate():
    formulas, variable = catalog()
    for key, templates in variable.items():
        cmd, detail = formulas[key]
        for i, template in enumerate(templates):
            part = 0 if i < 12 else 1 + (i-12)//2
            for j in range(21 if not part else 3):
                index = j if not part else j + 3*(i % 2)
                name = FILES[index]
                path = FOLDERS[i if not part else 11+part] + "/" + name
                if key in DIRS:
                    path = path.rsplit(".", 1)[0]
                values = dict(p=path, n=1+(i*7+j)%30 if not part else 31+(i-12)*3+j,
                              q=PATTERNS[(i+j)%10] if not part else ("B.7", "rue d'or", "-abc", "[OK]")[i-12])
                args = {k:v for k,v in values.items() if "{"+k+"}" in cmd}
                command = cmd.format(**{k:shlex.quote(str(v)) for k,v in args.items()})
                prompt = template
                if j % 7 == 2:
                    prompt = re.sub(r"(?i)\b(\w{2})(\w)(\w)(\w{3,})", r"\1\3\2\4", template, count=1)
                quote = "« {} »" if j % 2 == 0 else '"{}"'
                question = prompt.format(**{k:v if k=="n" else quote.format(v) for k,v in args.items()})
                explanation = detail.format(**args)
                yield SETS[part], dict(intent=key, kind="command", group=f"{key}-{i}",
                    instruction=question, args=args, typo=prompt != template,
                    command=command, explanation=explanation, response=command+"\n"+explanation)
    fixed = table("system.txt")
    fixed.update({k:v for k,*v in records("fixed.txt")})
    reserve = table("reserve.txt")
    for key, questions in fixed.items():
        cmd, detail = formulas[key]
        for i, question in enumerate(questions + reserve[key]):
            yield SETS[max(0, i-len(questions)+1)], dict(intent=key, kind="command",
                instruction=question, args={}, command=cmd, explanation=detail,
                response=cmd+"\n"+detail, group=f"{key}-{i}")
    for kind, reason, response, *questions in records("dialogue.txt"):
        if reason == "autre_linux":
            continue
        for i, question in enumerate(questions + reserve[reason]):
            yield SETS[max(0, i-len(questions)+1)], dict(kind=kind, reason=reason,
                instruction=question, response=response, group=f"{reason}-{i}")


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def audit(rows):
    seen, groups, paths, shapes = {}, {}, {}, {}
    result = {s:[] for s in SETS}
    duplicates = 0
    for split, row in rows:
        key = norm(row["instruction"])
        if not key or not row["response"].strip():
            raise ValueError("Exemple vide")
        if key in seen:
            if seen[key] != (split, row["response"]):
                raise ValueError("Contradiction ou fuite "+key)
            duplicates += 1
            continue
        seen[key] = split, row["response"]
        shape = norm(re.sub(r'« .*? »|"[^"]*"|\b\d+\b', " ARG ", row["instruction"]))
        for index, value in ((groups,row["group"]), (paths,row.get("args",{}).get("p")), (shapes,shape)):
            if value and index.setdefault(value,split) != split:
                raise ValueError("Scénario partagé "+value)
        result[split].append(dict(row,id=f"{split}-{len(result[split])+1:05d}"))
    for shape, split in shapes.items():
        if split == "train":
            continue
        for other, dest in shapes.items():
            if dest != split and SequenceMatcher(None,shape,other).quick_ratio() >= .94:
                if SequenceMatcher(None,shape,other).ratio() >= .94:
                    raise ValueError(f"Trop proche {shape} / {other}")
    return result, duplicates


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run():
    data, dropped = audit(generate())
    tok = tokenizer()
    OUT.mkdir(parents=True,exist_ok=True)
    inputs = [*BASE.glob("*.txt"), BASE/"references.json", VOCAB2,
              *(BASE.parent/"v2"/name for name in ("catalog.json","fixed.txt","variable.txt","dialogue.txt")),
              ROOT/"src/axalis_ai/inference/dialogue.py", ROOT/"src/axalis_ai/data/v2.py", BASE.parents[1]/"src/axalis_ai/data/v25/build.py"]
    stats = dict(inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(inputs)},
                 duplicates_removed=dropped, contradictions=0, shared_groups=0)
    for split, rows in data.items():
        dest = OUT/(split+".jsonl")
        dest.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode())
        stats[split] = dict(rows=len(rows), groups=len({r["group"] for r in rows}),
            intents=Counter(r["intent"] for r in rows if "intent" in r),
            kinds=Counter(r["kind"] for r in rows), typos=sum(r.get("typo",False) for r in rows),
            commands=len({r["command"] for r in rows if "command" in r}), sha256=sha(dest))
    text = "\n\n".join(r["instruction"]+"\n"+r["response"] for r in data["train"])+"\n"
    tokens = tok.encode(text)
    if tok.decode(tokens) != text or len(tokens)<250000 or len(data["train"])<5000:
        raise ValueError("Volume ou décodage")
    path = OUT/"pretrain.txt"
    path.write_bytes(text.encode())
    stats.update(tokens=len(tokens), pretrain_sha256=sha(path))
    REPORT.write_bytes((json.dumps(stats,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode())
    print(len(tokens), [len(v) for v in data.values()])


if __name__ == "__main__":
    run()
