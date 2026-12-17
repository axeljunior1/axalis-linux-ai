"""Décodeur causal avec mélange appris génération/copie, sans grammaire Bash."""
import torch
from torch import nn
from .gpt import GPT, config
from ..tokenizer.bpe import ANSWER, USER, EOS


class Decoder(GPT):
    def __init__(self,mode,profile="micro"):
        super().__init__(dict(config(profile),context_length=256,vocab_size=1024))
        self.copy = mode=="copy"
        if self.copy:
            d = self.cfg["d_model"]
            self.query = nn.Linear(d,32)
            self.key = nn.Linear(d,32)
            self.gate = nn.Linear(d,1)
            self.match = nn.Parameter(torch.tensor([3.,1.]))

    def forward(self,x,positions):
        # positions [lot, sorties], jamais de lecture de la réponse par le pointeur.
        b,t = x.shape
        idx = torch.arange(t)
        h = self.norm(self.blocks(self.tokens(x)+self.pos(idx)))
        target = h[torch.arange(b)[:,None],positions]
        scores = self.head(target)
        scores[:,:,:2] = -torch.inf
        scores[:,:,USER:ANSWER+1] = -torch.inf
        if not self.copy:
            return scores.log_softmax(-1)
        mask = (x==ANSWER).cumsum(1).eq(0) & (idx>=2)
        keys = self.key(h)
        att = self.query(target) @ keys.transpose(1,2) / 32**.5
        # Similarité du préfixe local avec celui qui précède le token source.
        for j in range(2):
            last = x.gather(1,(positions-j).clamp_min(0))
            att = att+self.match[j]*(last[:,:,None]==x.roll(j+1,1)[:,None,:])
        weights = att.masked_fill(~mask[:,None,:],-torch.inf).softmax(-1)
        gate = self.gate(target).sigmoid()
        probs = (1-gate)*scores.softmax(-1)
        probs = probs.scatter_add(2,x[:,None,:].expand_as(weights),gate*weights)
        return probs.clamp_min(1e-30).log()

    @torch.inference_mode()
    def decode(self,prompts,limit=96):
        lengths = torch.tensor(list(map(len,prompts)))
        if min(lengths)<4 or max(lengths)+limit>256:
            raise ValueError("Contexte invalide")
        seq = torch.zeros(len(prompts),int(max(lengths))+limit,dtype=torch.long)
        for i,p in enumerate(prompts):
            seq[i,:len(p)] = torch.tensor(p)
        alive = torch.arange(len(seq))
        for step in range(limit):
            pos = lengths[alive]+step
            nxt = self(seq[alive,:int(pos.max())],pos[:,None]-1)[:,0].argmax(-1)
            seq[alive,pos] = nxt
            alive = alive[nxt!=EOS]
            if not len(alive):
                break
        return [s[len(p):len(p)+limit].tolist() for s,p in zip(seq,prompts)]
