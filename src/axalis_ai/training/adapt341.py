"""Adaptation ciblée, en conservant les poids et mesures de départ."""
import json
import torch
from .v341 import train, encode, restore, SEEDS, REPORT, ROOT, sha, load
from ..data.extra341 import PATH

RESULT = ROOT/"reports/adapt-v341.json"


def main():
    torch.set_num_threads(4)
    reference = json.loads(REPORT.read_bytes())
    check = json.loads((ROOT/"reports/extra-v341.json").read_bytes())
    if check["corpus"]!=sha(PATH) or len(reference["runs"])!=3:
        raise ValueError("Contrôles ou entraînement incomplets")
    val = load("validation")
    data = list(map(json.loads,PATH.read_bytes().splitlines()))+load("train")[::5]
    stats = dict(parent=sha(REPORT),extra=sha(PATH),runs=[])
    for seed in SEEDS:
        net = restore(seed)
        items = encode(data,net.vocab,net.outputs)
        stats["runs"].append(train(seed,net.vocab,net.outputs,items,val,net))
    stats["chosen"] = sorted(stats["runs"],key=lambda r:r["best"])[1]["seed"]
    RESULT.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
