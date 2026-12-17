"""Prédictions libres. Sélection exclusivement sur validation."""
import argparse
import json
import shlex
import statistics
import time
from collections import Counter
import torch
from ..training.v34 import CK, ROOT, SEEDS, MODES, SIZES, RUN, Decoder, DIALOGUE
from ..inference.cached34 import generate
from ..data.v34 import read, LOCK, sha, tokenizer

DEV = ROOT/"reports/validation-v34.json"


def restore(mode,seed,size):
    net = Decoder(mode)
    net.load_state_dict(torch.load(CK/f"v34-{mode}-{seed}-{size}.pt",weights_only=True))
    return net.eval()


def measure(net,data,tok,samples=False):
    prompts = [tok.prompt(r["instruction"]) for r in data]
    outputs = []
    for i in range(0,len(data),48):
        outputs.extend(generate(net,prompts[i:i+48],limit=128))
    texts = [tok.decode(ids,errors="replace") for ids in outputs]
    return scores(data,texts,samples)


def scores(data,texts,samples=False):
    result = Counter()
    examples = []
    for row,text in zip(data,texts,strict=True):
        line = text.partition("\n")[0]
        kind = row["kind"]
        command = row.get("command")
        if line not in DIALOGUE.values() and line.strip():
            result["proposed"] += 1
            result["wrong"] += int(command!=line)
        if kind!="command":
            result[kind] += int(text==DIALOGUE[kind])
            continue
        result["command"] += int(line==command)
        result["full"] += int(text==row["response"])
        result["utility"] += int(line.split()[:1]==command.split()[:1])
        try:
            parts = shlex.split(line)
        except ValueError:
            result["bad_quotes"] += 1
            parts = []
        for k,v in row["args"].items():
            result[k] += int(str(v) in parts)
        if samples and row["intent"] in ("cat","head","grep","bytes","pwd","usage","ls","words") and not any(
                x["intent"]==row["intent"] for x in examples):
            examples.append(dict(intent=row["intent"],question=row["instruction"],
                                 expected=row["response"],generated=text))
    return dict(counts=dict(result),examples=examples)


def summary(results):
    return {key:dict(mean=round(statistics.mean(values),3),sd=round(statistics.stdev(values),3))
            for key in ("command","utility","p","n","q","full","clarify","decline","proposed","wrong","bad_quotes")
            for values in [[r.get(key,0) for r in results]]}


def main(follow=False):
    torch.set_num_threads(2)
    tok = tokenizer()
    val = read("validation")
    results = {}
    deadline = time.monotonic()+1800
    for seed in SEEDS:
        for mode in MODES:
            while True:
                report = json.loads(RUN.read_bytes())
                if report["corpus"]!=sha(LOCK):
                    raise ValueError("Corpus différent")
                if any(r["seed"]==seed and r["mode"]==mode for r in report["runs"]):
                    break
                if not follow or time.monotonic()>deadline:
                    raise ValueError("Entraînements incomplets")
                time.sleep(5)
            for size in SIZES:
                counts = measure(restore(mode,seed,size),val,tok)["counts"]
                results[mode,seed,size] = counts
                print(mode,seed,size,counts,flush=True)
    profiles = []
    for size in SIZES:
        for mode in MODES:
            values = [results[mode,s,size] for s in SEEDS]
            means = summary(values)
            profiles.append(dict(mode=mode,size=size,runs=values,stats=means))
            print(mode,size,means["command"],means["p"],flush=True)
    best = max(profiles,key=lambda p:(p["stats"]["command"]["mean"],p["stats"]["p"]["mean"],
                                       -p["stats"]["wrong"]["mean"]))
    middle = sorted(range(3),key=lambda i:best["runs"][i]["command"])[1]
    chosen = dict(mode=best["mode"],size=best["size"],seed=SEEDS[middle])
    DEV.write_text(json.dumps(dict(corpus=sha(LOCK),profiles=profiles,chosen=chosen),indent=2)+"\n",encoding="utf8")
    print("Selected",chosen,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow",action="store_true")
    main(parser.parse_args().follow)
