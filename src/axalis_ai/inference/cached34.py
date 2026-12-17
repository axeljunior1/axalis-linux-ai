"""Décodage glouton avec réutilisation des clés et valeurs causales sur CPU."""
import torch
from torch.nn.functional import scaled_dot_product_attention
from ..tokenizer.bpe import EOS, ANSWER, USER


@torch.inference_mode()
def generate(net,prompts,limit=96):
    lengths = torch.tensor([len(p) for p in prompts])
    width = int(lengths.max())
    b = len(prompts)
    if int(lengths.min())<4 or width+limit>256:
        raise ValueError("Contexte invalide")
    src = torch.zeros(b,width,dtype=torch.long)
    for i,p in enumerate(prompts):
        src[i,:len(p)] = torch.tensor(p)
    index = torch.arange(b)
    columns = torch.arange(width)
    visible = columns<lengths[:,None]
    allowed = visible & (columns>=2) & (src!=ANSWER)
    cache = []
    result = torch.zeros((b,limit),dtype=torch.long)
    done = torch.zeros(b,dtype=torch.bool)
    for step in range(limit):
        if not step:
            h = net.tokens(src)+net.pos(columns)
        else:
            h = net.tokens(result[:,step-1:step])+net.pos(lengths[:,None]+step-1)
            visible = torch.cat((visible,torch.ones(b,1,dtype=torch.bool)),1)
        for i,block in enumerate(net.blocks):
            _,t,d = h.shape
            q,k,v = block.qkv(block.norm1(h)).view(b,t,3,block.heads,d//block.heads).permute(2,0,3,1,4)
            if not step:
                cache.append((k,v))
                a = scaled_dot_product_attention(q,k,v,is_causal=True)
            else:
                k = torch.cat((cache[i][0],k),2)
                v = torch.cat((cache[i][1],v),2)
                cache[i] = k,v
                a = scaled_dot_product_attention(q,k,v,attn_mask=visible[:,None,None,:])
            h = h+block.proj(a.transpose(1,2).reshape(b,t,d))
            h = h+block.mlp(block.norm2(h))
        h = net.norm(h)
        if not step:
            if net.copy:
                keys = net.key(h)
            last = h[index,lengths-1]
            history = [src[index,lengths-1],src[index,lengths-2]]
        else:
            last = h[:,0]
            history = [result[:,step-1],history[0]]
        scores = net.head(last)
        scores[:,:2] = -torch.inf
        scores[:,USER:ANSWER+1] = -torch.inf
        if net.copy:
            att = (net.query(last)[:,None,:] @ keys.transpose(1,2)).squeeze(1)/32**.5
            for j,token in enumerate(history):
                att += net.match[j]*(token[:,None]==src.roll(j+1,1))
            weights = att.masked_fill(~allowed,-torch.inf).softmax(-1)
            gate = net.gate(last).sigmoid()
            scores = ((1-gate)*scores.softmax(-1)).scatter_add(1,src,gate*weights)
        token = scores.argmax(-1)
        result[:,step] = token.masked_fill(done,0)
        done |= token==EOS
        if done.all():
            break
    return result.tolist()
