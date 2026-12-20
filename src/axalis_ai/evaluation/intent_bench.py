"""Benchmark Windows isolé des intentions V3.4.3."""
import json
import random
import re
import sys
import time
import torch
from ..training import v342 as train
from ..data.v343 import fetch, LOCK, load, read, ROOT, sha
from ..data.v344 import fetch as latest
from ..data.v34 import read as historical
from ..inference.pointer import parse, clean
from ..model.intent342 import render

OUT = ROOT/".axalis-local/intent-bench"
ENGINES = ("axalis","tfidf","fasttext")


def normalize(q):
    text,_ = parse(q)
    return " ".join(re.findall(r"\w+",clean(text)))


def corpus():
    base = load("train")
    return base+[r for r in base if not r.get("args")]*3+(read("extra")+fetch("extra"))*8


def artifact(engine):
    return OUT/{"axalis":"bench-focus-19.pt","tfidf":"tfidf.joblib","fasttext":"intent.bin"}[engine]


def fit(engine):
    data = corpus()
    dest = artifact(engine)
    if engine=="axalis":
        val = fetch("validation")
        old = train.restore(19,"adapt341")
        segments = [s for _,s in old.predict([r["instruction"] for r in val])]
        train.CK = OUT
        start = time.perf_counter()
        train.fit(19,"focus",data,val,segments,version="bench",lock=LOCK)
    elif engine=="tfidf":
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        start = time.perf_counter()
        model = make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True),
                              LogisticRegression(C=8,max_iter=300,tol=.0001))
        model.fit([normalize(r["instruction"]) for r in data],[train.label(r) for r in data])
        joblib.dump(model,dest,compress=3)
    else:
        import fasttext
        start = time.perf_counter()
        random.Random(19).shuffle(data)
        source = OUT/"train.txt"
        source.write_bytes("".join("__label__"+train.label(r)+" "+normalize(r["instruction"])+"\n"
                                   for r in data).encode())
        model = fasttext.train_supervised(str(source),epoch=20,lr=.5,dim=32,wordNgrams=2,
                                          bucket=8192,minCount=1,thread=1,verbose=0)
        model.save_model(str(dest))
    report = dict(train_s=round(time.perf_counter()-start,3),samples=len(data),
                  bytes=dest.stat().st_size,train_peak_mib=round(train.peak_mb(),1))
    print(engine,report,flush=True)
    (OUT/(engine+".json")).write_text(json.dumps(report),encoding="utf8")

def prepare():
    old = train.restore(19,"adapt341")
    sets = {"v344":latest("test"),"v343":fetch("test"),"v342":read("test"),"v34":historical("test")}
    samples = []
    for name,rows in sets.items():
        segments = old.predict([r["instruction"] for r in rows])
        samples.extend((name,r,s) for r,(_,s) in zip(rows,segments,strict=True))
    known = {normalize(r["instruction"]) for r in corpus()}
    (OUT/"novel.json").write_text(json.dumps([normalize(r["instruction"]) not in known for _,r,_ in samples]))
    (OUT/"questions.json").write_text(json.dumps(samples),encoding="utf8")


def classifier(engine):
    if engine=="axalis":
        train.CK = OUT
        return train.trained("focus",19,version="bench",lock=LOCK).classify
    if engine=="tfidf":
        import joblib
        model = joblib.load(artifact(engine))
        return lambda qs:model.predict([normalize(q) for q in qs]).tolist()
    import fasttext
    model = fasttext.load_model(str(artifact(engine)))
    def classify(qs):
        labels,_ = model.predict([normalize(q) for q in qs])
        return [s[0].removeprefix("__label__") for s in labels]
    return classify


def score(rows,keys,patterns):
    from collections import Counter
    from ..training.v34 import DIALOGUE
    counts = Counter()
    for (_,row,args),key in zip(rows,keys,strict=True):
        line = render(patterns[key],args)
        ok = line==train.expected(row)
        counts["intent"] += int(key==train.label(row))
        counts[row["kind"]] += int(ok)
        counts["total_"+row["kind"]] += 1
        counts["wrong_command"] += int(not ok and line not in DIALOGUE.values())
        counts["false_decline"] += int(row["kind"]=="command" and key=="decline")
    return dict(counts)


def evaluate(engine):
    from statistics import median
    rows = json.loads((OUT/"questions.json").read_bytes())
    qs = [r["instruction"] for _,r,_ in rows]
    patterns = torch.load(artifact("axalis"),weights_only=True,map_location="cpu")["patterns"]
    predict = classifier(engine)
    predict(qs[:20])
    times,keys = [],[]
    order = list(range(len(qs)))
    random.Random(19).shuffle(order)
    for i in order:
        start = time.perf_counter_ns()
        keys.append(predict([qs[i]])[0])
        times.append((time.perf_counter_ns()-start)/1000)
    ordered = [rows[i] for i in order]
    novel = json.loads((OUT/"novel.json").read_bytes())
    results = {}
    for name in ("all","v344","v343","v342","v34"):
        pairs = [(r,k) for r,k in zip(ordered,keys,strict=True) if name=="all" or r[0]==name]
        subset,labels = zip(*pairs)
        results[name] = score(subset,labels,patterns)
    unseen = [(rows[i],k) for i,k in zip(order,keys,strict=True) if novel[i]]
    results["novel"] = score(*zip(*unseen),patterns)
    stats = json.loads((OUT/(engine+".json")).read_bytes())
    stats.update(median_us=round(median(times),2),p95_us=round(sorted(times)[int(.95*len(times))],2),
                 inference_peak_mib=round(train.peak_mb(),1),results=results)
    (OUT/(engine+"-eval.json")).write_text(json.dumps(stats),encoding="utf8")
    print(engine,stats["results"]["all"],flush=True)

def main():
    import subprocess
    if len(sys.argv)==3 and sys.argv[1]=="eval":
        evaluate(sys.argv[2])
        return
    prepare()
    results = {}
    for engine in ENGINES:
        subprocess.run([sys.executable,"-m",__spec__.name,"eval",engine],check=True)
        results[engine] = json.loads((OUT/(engine+"-eval.json")).read_bytes())
    known = {normalize(r["instruction"]) for r in corpus()}
    rows = json.loads((OUT/"questions.json").read_bytes())
    report = dict(questions=len(rows),same_masked_text=sum(normalize(r["instruction"]) in known for _,r,_ in rows),
                  extractor_bytes=(train.CK/"adapt341-19.pt").stat().st_size,
                  corpus=sha(LOCK),engines=results)
    (ROOT/"reports/benchmark-intentions.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)==3 and sys.argv[1]=="fit":
        fit(sys.argv[2])
    else:
        main()
