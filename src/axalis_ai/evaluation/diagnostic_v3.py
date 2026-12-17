"""Diagnostic sur des paires d'entraînement et de validation, hors test."""
import json
import torch
from ..training.v3 import rows, ROOT, CK, tokenizer
from ..training.v2 import restore


def pairs():
    train = rows("train")
    for row in rows("validation"):
        args = row["args"] if row.get("args") else {}
        if not args.get("p","").endswith(("/janvier","/janvier.txt")):
            continue
        seen = next(r for r in train if r.get("intent")==row["intent"])
        path = seen["args"]["p"]
        new_path = args["p"]
        yield seen, {k:v.replace(path,new_path) if isinstance(v,str) else v
                     for k,v in seen.items() if k != "args"}, row


def main():
    torch.set_num_threads(2)
    tok = tokenizer()
    results = {}
    samples = list(pairs())
    for name in ("micro","v1"):
        model = restore(CK/f"v3-{name}.pt")
        results[name] = {}
        for label,group in zip(("seen","changed_path","validation"),zip(*samples)):
            correct = utility = 0
            examples = []
            for row in group:
                q = row["instruction"]
                text = tok.decode(model.generate(tok.prompt(q),80),errors="replace")
                line = text.partition("\n")[0]
                correct += line==row["command"]
                utility += line.split()[:1]==row["command"].split()[:1]
                if row["intent"] in ("bytes","cat","ls"):
                    examples.append(dict(question=q,expected=row["command"],first_line=line))
            results[name][label] = dict(total=len(group),commands=correct,
                                       utility=utility,examples=examples)
    (ROOT/"reports/diagnostic-v3.json").write_text(
        json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
