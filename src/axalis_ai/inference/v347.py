"""Moteur expérimental local. Aucune commande exécutée."""
import json
import torch
from ..training.v347 import CK, LOCK, REPORT, SEEDS, Detector, fingerprints, sha
from ..training.v343 import model, restore
from ..model.detector347 import combine


def detectors():
    report = json.loads(REPORT.read_bytes())
    if report["corpus"]!=sha(LOCK) or fingerprints()!=json.loads(LOCK.read_bytes()):
        raise ValueError("Empreintes différentes")
    if [r["seed"] for r in report["runs"]]!=list(SEEDS):
        raise ValueError("Sélection incomplète")
    nets = {}
    for run in report["runs"]:
        seed = run["seed"]
        path = CK/f"v347-{seed}.pt"
        if sha(path)!=run["sha"]:
            raise ValueError(seed)
        net = Detector()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        nets[seed] = net.eval(),run["threshold"]
    return report["chosen"],nets


class Assistant:
    def __init__(self):
        seed,nets = detectors()
        self.detector,self.threshold = nets[seed]
        self.extractor = restore(19,"adapt341")
        self.base = model(19)

    def predict(self,questions):
        segments = [s for _,s in self.extractor.predict(questions)]
        lines = [line for line,_ in self.base.predict(questions,segments)]
        return combine(lines,self.detector.scores(questions),self.threshold)


if __name__=="__main__":
    torch.set_num_threads(2)
    print(Assistant().predict([input("Question Linux > ")])[0])
