"""Une évaluation finale après sélection sur validation."""
import json
import statistics
import time
import torch
from .v34 import DEV, ROOT, sha, LOCK, restore, read, tokenizer, measure, generate, scores, DIALOGUE
from ..inference import selective


def main():
    report = json.loads(DEV.read_bytes())
    if report["corpus"]!=sha(LOCK):
        raise ValueError("Corpus différent")
    torch.set_num_threads(2)
    chosen = report["chosen"]
    model = restore(**chosen)
    tok = tokenizer()
    val = read("validation")
    times = []
    for r in val[::7]:
        prompt = tok.prompt(r["instruction"])
        start = time.perf_counter()
        generate(model,[prompt],128)
        times.append(1000*(time.perf_counter()-start))
    data = read("test")
    result = measure(model,data,tok,True)
    baseline,version = selective.load()
    def structured(r):
        kind,_,text = baseline.predict(r["instruction"])
        return DIALOGUE.get(kind,text)
    other = scores(data,[structured(r) for r in data])
    result.update(chosen=chosen,validation=sha(DEV),structured_version=version,
                  structured=other["counts"],latency_validation_ms=dict(n=len(times),
                  median=statistics.median(times),p95=sorted(times)[56]))
    print(chosen,result["counts"],result["latency_validation_ms"],flush=True)
    (ROOT/"reports/test-v34.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
