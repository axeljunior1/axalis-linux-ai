import json
from ..tokenizer.bpe import ROOT, save_report, sha
from ..training.train import CK
from ..validation.guard import verified


def compare():
    raw = json.loads((ROOT/"reports/raw-evaluation.json").read_text(encoding="utf-8"))
    if raw["checkpoint_sha256"] != sha((CK/"sft-v1.pt").read_bytes()):
        raise ValueError("Relancer le benchmark sur le checkpoint courant")
    summary = {}
    for key in ("cases", "probes"):
        items = raw[key]
        accepted = [verified(r["question"], r["raw"]) for r in items]
        summary[key] = dict(total=len(items), accepted=sum(accepted),
                            abstained=len(items)-sum(accepted))
        if key == "cases":
            summary[key].update(raw_correct=sum(r["exact"] for r in items),
                                filtered_correct=sum(a and r["exact"] for a, r in zip(accepted, items)),
                                filtered_wrong=sum(a and not r["exact"] for a, r in zip(accepted, items)))
    save_report("guard", summary)
    print(summary)


if __name__ == "__main__":
    compare()
