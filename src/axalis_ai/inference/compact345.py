"""Inférence CPU unitaire. Fusion de la partie affine après normalisation."""
import numpy as np


class Compact:
    def __init__(self,net):
        if net.training:
            raise ValueError("Évaluation requise")
        norm,_,linear = net.head
        self.names = net.names
        self.encode = net.encode
        self.emb = net.emb.weight.detach().cpu().numpy()
        self.pad = net.emb.padding_idx
        self.eps = norm.eps
        w = linear.weight.detach().cpu().numpy()
        self.weight = w*norm.weight.detach().cpu().numpy()
        self.bias = linear.bias.detach().cpu().numpy()+w@norm.bias.detach().cpu().numpy()

    def predict_one(self,q):
        ids = [i for i in self.encode(q) if i!=self.pad]
        x = self.emb[ids].mean(axis=0) if ids else np.zeros(self.emb.shape[1],dtype=np.float32)
        x -= x.mean()
        x /= np.sqrt((x*x).mean()+self.eps)
        return self.names[(self.weight@x+self.bias).argmax()]
