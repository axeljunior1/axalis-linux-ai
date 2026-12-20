"""Évaluation locale facultative. Aucune question ou réponse publiée."""
import json
import torch
from .v346 import ROOT, engines, compare, restore, DIALOGUE
from ..data.v346 import shapes, rows, load, read, previous, fetch, historical
from .v345 import probe

SOURCE = ROOT/".axalis-local/questions-v346.jsonl"


def parse_questions(text):
    data = []
    for i,line in enumerate(text.splitlines(),1):
        try:
            row = json.loads(line)
            if row["kind"] not in ("command","decline","clarify"):
                raise ValueError
            fields = ["instruction"]+(["command"] if row["kind"]=="command" else [])
            if set(row)!=set(fields+["kind"]):
                raise ValueError
            for key in fields:
                if not isinstance(row[key],str) or not row[key].strip() or not row[key].isprintable():
                    raise ValueError
            if row.get("command") in DIALOGUE.values():
                raise ValueError
        except (KeyError,ValueError,TypeError):
            raise ValueError(f"Ligne invalide {i}") from None
        data.append(row)
    if not data or len(shapes(data))!=len(data):
        raise ValueError("Jeu vide ou formulations répétées")
    return data


def main():
    data = parse_questions(SOURCE.read_text(encoding="utf-8-sig"))
    known = load("train")+probe()+rows("test")+rows("extra")+fetch("extra")+fetch("test")
    for get in (historical,read,previous):
        known += get("validation")+get("test")
    if shapes(data)&shapes(known+read("extra")+previous("extra")):
        raise ValueError("Formulation déjà utilisée")
    torch.set_num_threads(2)
    chosen,nets = engines()
    results = compare(data,nets,restore(19,"adapt341"))
    print(json.dumps(dict(chosen=chosen,results=results),indent=2))


if __name__=="__main__":
    main()
