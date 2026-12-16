"""Évaluation hors ligne. Bash analyse la syntaxe sans exécution."""
import os
import shutil
import subprocess
import time
from pathlib import Path
import torch
from ..training.train import CK, load, peak_mb
from ..tokenizer.bpe import BPE, rows, save_report, sha, build

BASH = (Path(os.environ.get("ProgramFiles", "C:/Program Files"))/"Git/usr/bin/bash.exe"
        if os.name == "nt" else shutil.which("bash"))


def syntax(command):
    if not command.strip() or "\0" in command:
        return False
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    check = subprocess.run([str(BASH), "--noprofile", "--norc", "-n", "-s"],
                           input=(command+"\n").encode(), capture_output=True,
                           timeout=5, env=env)
    if check.returncode not in (0, 2):
        raise RuntimeError(check.stderr.decode(errors="replace"))
    return check.returncode == 0


def sample(model, tok, question):
    times = []
    start = time.perf_counter()
    ids = model.generate(tok.prompt(question), on_token=lambda _: times.append(time.perf_counter()))
    raw = tok.decode(ids, errors="replace")
    duration = time.perf_counter()-start
    return dict(raw=raw, first_ms=1000*(times[0]-start), latency_ms=duration*1000,
                tokens=len(ids), tokens_s=len(ids)/duration)


def main():
    build()
    path = CK/"sft-v1.pt"
    torch.set_num_threads(4)
    model, state = load(path)
    model.eval()
    tok = BPE.load()
    if state["step"] != state["steps"]:
        raise ValueError("Entraînement incomplet")
    assert syntax("pwd") and not syntax("echo '")
    del state
    # Échauffement uniquement sur une demande du lot train.
    sample(model, tok, rows("train")[0]["instruction"])
    cases = []
    for row in rows("test"):
        result = sample(model, tok, row["instruction"])
        cmd, _, explanation = result["raw"].partition("\n")
        expected, _, reference = row["response"].partition("\n")
        cases.append(dict(id=row["id"], intent=row["intent"], category=row["scenario"],
                          question=row["instruction"], expected=expected, command=cmd,
                          syntax=syntax(cmd), exact=cmd == expected,
                          explanation_exact=explanation == reference, **result))
    probes = []
    for question in ("Montre-moi ça.", "Quelle sera la météo demain ?"):
        probes.append(dict(question=question, **sample(model, tok, question)))
    timings = {}
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        question = rows("train")[0]["instruction"]
        sample(model, tok, question)
        samples = [sample(model, tok, question) for _ in range(3)]
        timings[threads] = {k: sum(s[k] for s in samples)/3
                            for k in ("tokens_s", "latency_ms", "first_ms", "tokens")}
    result = dict(cases=cases, probes=probes, threads=timings, peak_mib=peak_mb(),
                  checkpoint_bytes=path.stat().st_size, checkpoint_sha256=sha(path.read_bytes()),
                  syntax_rate=sum(c["syntax"] for c in cases)/len(cases),
                  exact_rate=sum(c["exact"] for c in cases)/len(cases),
                  tokens_s=sum(c["tokens"] for c in cases)*1000/sum(c["latency_ms"] for c in cases),
                  mean_first_ms=sum(c["first_ms"] for c in cases)/len(cases),
                  mean_latency_ms=sum(c["latency_ms"] for c in cases)/len(cases))
    save_report("raw-evaluation", result)
    print([(c["command"], c["syntax"]) for c in cases])


if __name__ == "__main__":
    main()
