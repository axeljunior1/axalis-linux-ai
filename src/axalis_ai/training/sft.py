import argparse
import torch
from .train import CK, Run, load, measure, execute, SEED
from ..tokenizer.bpe import BPE, EOS, rows, save_report, build


def pairs(tok, split):
    items = []
    for row in rows(split):
        prefix = tok.prompt(row["instruction"])
        items.append((prefix+tok.encode(row["response"])+[EOS], len(prefix)))
    return items


def compare(model, tok):
    model.eval()
    samples = []
    for split in ("train", "validation"):
        for row in rows(split)[:2]:
            ids = model.generate(tok.prompt(row["instruction"]))
            samples.append(dict(split=split, question=row["instruction"],
                                raw=tok.decode(ids, errors="replace"), reference=row["response"]))
    return dict(validation_loss=measure(model, pairs(tok, "validation")), samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    build()
    tok = BPE.load()
    model, state = load(CK/"pretrain-v1.pt")
    if state["step"] != state["steps"]:
        raise ValueError("Préentraînement incomplet")
    items = pairs(tok, "train")
    before = compare(model, tok)
    run = (Run.resume(CK/"sft-v1.pt", items) if args.resume else
           Run(model, items, args.steps, 0.0005))
    execute(run, "sft-v1")
    after = compare(run.model, tok)
    save_report("comparison", dict(before=before, after=after))
    print("Validation", before["validation_loss"], after["validation_loss"])
