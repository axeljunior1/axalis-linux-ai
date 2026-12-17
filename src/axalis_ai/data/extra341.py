"""Variations des dossiers et des noms en conservant les arguments supervisés."""
import json
from .v341 import DATA, load, spans, command, verify

PATH = DATA/"extra.jsonl"


def extra():
    for i,r in enumerate(load("train")[:4788]):
        old = r["args"]["p"]
        group,leaf = old.split("/")
        number = (i%252)*17%97+1
        folder = (f"équipe {number} {group}",f"{group} projet {number}",
                  f"mes fichiers {group}",f"session {number}-{group}",f"{number} {group}")[i%252%5]
        path = folder+"/"+leaf
        a,b = r["spans"]["p"]
        text = r["instruction"]
        quoted = text[:a].rstrip().endswith(("«",'"',"“"))
        instruction = text[:a]+(path if quoted else '"'+path+'"')+text[b:]
        args = dict(r["args"],p=path)
        cmd = command(r["intent"],args)
        row = dict(r,instruction=instruction,args=args,command=cmd,response=cmd+"\n"+r["explanation"])
        row["spans"] = spans(row)
        yield row


if __name__=="__main__":
    data = list(extra())
    assert len({r["instruction"] for r in data})==4788
    PATH.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data).encode())
    verify(data,PATH,"extra-v341.json")
