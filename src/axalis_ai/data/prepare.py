"""Préparation hors ligne. Aucune commande du corpus n'est exécutée."""
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")
FIELDS = "id instruction command explanation intent group source platform shell".split()


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(text):
    # Ne pas modifier les espaces internes, la casse ou les arguments Bash.
    return unicodedata.normalize("NFC", text.strip())


def collect(root):
    rows = []
    known = set()
    for source in read_lines(root / "data/sources.jsonl"):
        if (source["external_content"] is not False or not source["license"].strip()
                or source["id"] in known or not source["files"]):
            raise ValueError("Source à réexaminer")
        known.add(source["id"])
        for name in source["files"]:
            path = (root / name).resolve()
            if not path.is_relative_to((root / "data/fixtures").resolve()):
                raise ValueError("Chemin hors des exemples autorisés")
            for row in read_lines(path):
                if row["source"] != source["id"]:
                    raise ValueError("Source incohérente")
                rows.append(row)
    return rows


def prepare(rows, plan):
    index = {}
    for scenario, spec in plan.items():
        if not scenario or spec["split"] not in SPLITS or not spec["ids"]:
            raise ValueError("Scénario incorrect")
        for uid in spec["ids"]:
            if uid in index:
                raise ValueError("Affectation multiple")
            index[uid] = (scenario, spec["split"])
    parts = {s: [] for s in SPLITS}
    owners, prompts, ids = {}, {}, {}
    for row in sorted(rows, key=lambda x: x["id"]):
        if (any(not isinstance(row.get(f), str) or not row[f].strip() for f in FIELDS)
                or row.get("modifies_state") is not False or row["shell"] != "bash"
                or row["platform"] != "debian-kali"
                or any(c in row[f] for f in FIELDS for c in "\r\n\0")):
            raise ValueError("Exemple invalide")
        uid = row["id"]
        if uid not in index or ids.setdefault(uid, row) != row:
            raise ValueError("Identifiant inconnu ou contradictoire")
        scenario, split = index[uid]
        prompt = key(row["instruction"])
        for field in ("group", "intent", "command", "instruction"):
            token = (field, key(row[field]))
            if owners.setdefault(token, split) != split:
                raise ValueError(f"Fuite entre lots : {field}")
        payload = {f: row[f] for f in FIELDS if f not in ("id", "instruction")}
        if prompt in prompts:
            if prompts[prompt] != payload:
                raise ValueError("Réponses contradictoires")
            continue
        prompts[prompt] = payload
        parts[split].append(dict(row, scenario=scenario))
    if set(ids) != set(index) or not all(parts.values()):
        raise ValueError("Plan incomplet")
    return parts


def build(root=ROOT, output=None):
    rows = collect(root)
    plan = json.loads((root / "configs/splits.json").read_text(encoding="utf-8"))
    parts = prepare(rows, plan)
    total = sum(map(len, parts.values()))
    report = dict(input_rows=len(rows), retained=total, duplicates=len(rows)-total,
                  unique_commands=len({r["command"].split()[0] for r in rows}),
                  splits={}, files={})
    files = {}
    for split, items in parts.items():
        report["splits"][split] = dict(
            rows=len(items), percent=round(100*len(items)/total, 2),
            sources=dict(Counter(r["source"] for r in items)),
            commands=sorted({r["command"].split()[0] for r in items}),
            scenarios=sorted({r["scenario"] for r in items}))
        examples = []
        for r in items:
            answer = r["command"] + "\n" + r["explanation"]
            examples.append(encode(dict(id=r["id"], instruction=r["instruction"],
                                        response=answer, scenario=r["scenario"],
                                        source=r["source"], group=r["group"],
                                        intent=r["intent"])))
        files[f"{split}/sft.jsonl"] = ("\n".join(examples)+"\n").encode()
        if split == "train":
            docs = [r["instruction"]+"\n"+r["command"]+"\n"+r["explanation"] for r in items]
            files["train/pretrain.txt"] = ("\n\n".join(docs)+"\n").encode()
    report["files"] = {name: sha(data) for name, data in files.items()}
    manifest = (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)+"\n").encode()
    lock = root / "reports/dataset-v1.json"
    if lock.exists() and lock.read_text(encoding="utf-8") != manifest.decode():
        raise ValueError("Corpus v1 modifié. Réviser et versionner le manifeste.")
    if output is None:
        output = root / "data/processed/v1"
    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if not lock.exists():
        lock.write_bytes(manifest)
    return report


if __name__ == "__main__":
    print(encode(build()))
