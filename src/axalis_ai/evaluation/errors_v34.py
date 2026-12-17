"""Diagnostic des erreurs de première ligne, sans lecture du test."""
from collections import Counter
import json
import shlex
import torch
from .v34 import DEV, ROOT, restore, read, tokenizer, generate


def classify(row,line):
    if line==row["command"]:
        return "exact"
    if line.split()[:1]!=row["command"].split()[:1]:
        return "utility"
    try:
        parts = shlex.split(line)
    except ValueError:
        return "syntax"
    if row["args"] and row["args"]["p"] not in parts:
        return "path"
    return "options_or_format"


def main():
    torch.set_num_threads(2)
    chosen = json.loads(DEV.read_bytes())["chosen"]
    tok = tokenizer()
    model = restore(**chosen)
    data = [r for r in read("validation") if r["kind"]=="command"]
    counts = {"fixed":Counter(),"variable":Counter()}
    samples = {}
    paths = Counter()
    for i in range(0,len(data),48):
        group = data[i:i+48]
        generated = generate(model,[tok.prompt(r["instruction"]) for r in group],128)
        for row,tokens in zip(group,generated):
            text = tok.decode(tokens,errors="replace")
            line = text.partition("\n")[0]
            category = classify(row,line)
            key = "variable" if row["args"] else "fixed"
            counts[key][category] += 1
            if row["args"]:
                p = row["args"]["p"]
                paths["literal_substring"] += int(p in line)
                paths["invalid_utf8"] += int("�" in line)
                paths["quoted_expected"] += int(shlex.quote(p)!=p)
            samples.setdefault(key+"-"+category,dict(expected=row["command"],generated=line))
    result = dict(chosen=chosen,counts=counts,paths=paths,samples=samples)
    print(counts,paths)
    (ROOT/"reports/errors-v34.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
