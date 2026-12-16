"""Pilote CPU reproductible avec sauvegarde de l'état complet."""
import argparse
import ctypes
import os
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from ..model.gpt import GPT, config
from ..tokenizer.bpe import BPE, BOS, EOS, PAD, ROOT, DATA, VOCAB, build, rows, save_report, sha

CK = ROOT/"checkpoints"
SEED = 42


def peak_mb():
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
                ("n"+str(i), ctypes.c_size_t) for i in range(8)]
        info = Counters()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError("GetProcessMemoryInfo")
        return info.n0/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def corpus(tok):
    docs = (DATA/"train/pretrain.txt").read_text(encoding="utf-8").strip().split("\n\n")
    return [([BOS]+tok.encode(doc)+[EOS], 1) for doc in docs]


def batch(items):
    xs, ys = [], []
    for ids, start in items:
        xs.append(torch.tensor(ids[:-1]))
        ys.append(torch.tensor([-100]*(start-1)+ids[start:]))
    return pad_sequence(xs, True, PAD), pad_sequence(ys, True, -100)


def loss(model, xy):
    x, y = xy
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)


def load(path, vocab=VOCAB):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["vocab"] != vocab.read_text(encoding="utf-8"):
        raise ValueError("Vocabulaire incompatible")
    model = GPT(state["config"])
    model.load_state_dict(state["model"])
    return model, state


class Run:
    def __init__(self, model, items, steps, lr, batch_size=5):
        self.model, self.items, self.steps = model, items, steps
        self.lr, self.batch_size = lr, batch_size
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, steps, eta_min=lr/10)
        self.step, self.history, self.order = 0, [], []
        self.generator = torch.Generator().manual_seed(SEED)
        self.fingerprint = sha(repr(items).encode())

    def advance(self):
        if self.step >= self.steps:
            raise ValueError("Entraînement terminé")
        if not self.order:
            self.order = torch.randperm(len(self.items), generator=self.generator).tolist()
        idx = self.order[:self.batch_size]
        self.order = self.order[self.batch_size:]
        xy = batch([self.items[i] for i in idx])
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        value = loss(self.model, xy)
        value.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.opt.step()
        self.schedule.step()
        self.step += 1
        self.history.append(value.item())
        return int((xy[1] != -100).sum())

    def save(self, path):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=self.model.state_dict(), config=self.model.cfg,
                        vocab=getattr(self, "vocab", VOCAB).read_text(encoding="utf-8"), seed=getattr(self, "seed", SEED),
                        optimizer=self.opt.state_dict(), scheduler=self.schedule.state_dict(),
                        steps=self.steps, step=self.step, history=self.history, lr=self.lr,
                        batch_size=self.batch_size, fingerprint=self.fingerprint, order=self.order,
                        generator=self.generator.get_state(), rng=torch.get_rng_state()), tmp)
        tmp.replace(path)

    @classmethod
    def resume(cls, path, items, vocab=VOCAB):
        model, state = load(path, vocab)
        run = cls(model, items, state["steps"], state["lr"], state["batch_size"])
        run.vocab, run.seed = vocab, state['seed']
        if run.fingerprint != state["fingerprint"]:
            raise ValueError("Corpus incompatible")
        run.opt.load_state_dict(state["optimizer"])
        run.schedule.load_state_dict(state["scheduler"])
        run.step, run.history, run.order = state["step"], state["history"], state["order"]
        run.generator.set_state(state["generator"])
        torch.set_rng_state(state["rng"])
        return run


@torch.no_grad()
def measure(model, items):
    model.eval()
    return loss(model, batch(items)).item()


def execute(run, name, interval=25):
    path = CK/(name+".pt")
    initial = measure(run.model, run.items)
    start_step = run.step
    if start_step == run.steps:
        raise ValueError("Checkpoint déjà terminé")
    start = time.perf_counter()
    count = 0
    while run.step < run.steps:
        count += run.advance()
        if run.step % interval == 0 or run.step == run.steps:
            run.save(path)
    elapsed = time.perf_counter()-start
    stats = dict(start=start_step, end=run.step, threads=torch.get_num_threads(),
                 seed=SEED, initial_loss=initial, final_loss=measure(run.model, run.items),
                 seconds=elapsed, ms_step=1000*elapsed/(run.step-start_step),
                 target_tokens=count, tokens_s=count/elapsed, peak_mib=peak_mb(),
                 checkpoint_bytes=path.stat().st_size, lr=run.lr, batch=run.batch_size)
    save_report(name, stats)
    print(stats, flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["micro", "v1"])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    build()
    CK.mkdir(exist_ok=True)
    items = corpus(BPE.load())
    name = "pretrain-"+args.name
    if args.resume:
        run = Run.resume(CK/(name+".pt"), items)
    else:
        run = Run(GPT(config(args.name)), items, args.steps, 0.001)
    execute(run, name)
