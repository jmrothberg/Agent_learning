"""Coordinator-only BF16 Amazon-FMR/Ergo-dspark. No remote model code."""
from pathlib import Path
import mlx.core as mx

class DSpark:
    def __init__(self):
        self.w = mx.load(str(Path(__file__).with_name('dspark')/'model.safetensors'))
        mx.eval(self.w)
        assert self.w['fc.weight'].shape == (8192,40960)
        self.layers = [{k[len(p):]:v for k,v in self.w.items() if k.startswith(p)}
                       for p in (f'layers.{i}.' for i in range(5))]

    def start(self, model, offset):
        return DraftState(self, model, offset)

def norm(x,w,name):
    return mx.fast.rms_norm(x,w[name+'.weight'],1e-12)

def linear(x,w,name):
    return x @ w[name+'.weight'].T

def rope(x,offset):
    return mx.fast.rope(x,128,traditional=False,base=1000000.0,scale=1.0,offset=offset)

def heads(x, w, key):
    a = 'self_attn.'+key
    z = linear(x,w,a+'_proj').reshape(1,x.shape[1],-1,128).transpose(0,2,1,3)
    return z if key=='v' else norm(z,w,a+'_norm')

def draft_mask(past, rows):
    """Ergo uses causal sliding attention, including inside the draft block."""
    if past + rows <= 32768:
        return 'causal'
    q = past + mx.arange(rows)[:,None]
    k = mx.arange(past + rows)[None,:]
    return (k <= q) & (q - k < 32768)

class DraftState:
    def __init__(self, net, model, offset):
        self.net = net
        self.target = model
        self.kv = [None]*5
        self.offset = offset

    def extend(self, features, count):
        w = self.net.w
        x = mx.concatenate([f[:,:count] for f in features],axis=-1)
        x = norm(linear(x,w,'fc'),w,'hidden_norm')
        for i,layer in enumerate(self.net.layers):
            k = rope(heads(x,layer,'k'),self.offset)
            v = heads(x,layer,'v')
            if self.kv[i] is not None:
                k,v = [mx.concatenate([a,b],axis=2) for a,b in zip(self.kv[i],(k,v))]
            self.kv[i] = (k[:,:,-32768:], v[:,:,-32768:])
        self.offset += count
        mx.eval(self.kv)

    def propose(self, anchor, n):
        # Query 0 is the anchor. Never read future mask rows.
        x = self.target.model.embed_tokens(mx.array([[anchor]+[4]*7])).astype(mx.bfloat16)
        mask = draft_mask(self.kv[0][0].shape[2],x.shape[1])
        for layer,(k0,v0) in zip(self.net.layers,self.kv):
            y = norm(x,layer,'input_layernorm')
            q = rope(heads(y,layer,'q'),self.offset)
            k = mx.concatenate([k0,rope(heads(y,layer,'k'),self.offset)],axis=2)
            v = mx.concatenate([v0,heads(y,layer,'v')],axis=2)
            a = mx.fast.scaled_dot_product_attention(q,k,v,scale=128**-0.5,mask=mask)
            x = x+linear(a.transpose(0,2,1,3).reshape(1,8,-1),layer,'self_attn.o_proj')
            y = norm(x,layer,'post_attention_layernorm')
            gate = linear(y,layer,'mlp.gate_proj')
            x = x+linear(gate*mx.sigmoid(gate)*linear(y,layer,'mlp.up_proj'),layer,'mlp.down_proj')
        w = self.net.w
        h = norm(x[0,:n],w,'norm')
        base = self.target.lm_head(h)
        prev = mx.array(anchor)
        seq = []
        for i in range(n):
            latent = w['markov_head.markov_w1.weight'][prev]
            prev = mx.argmax(base[i]+linear(latent,w,'markov_head.markov_w2'))
            seq.append(prev)
        return mx.stack(seq).astype(mx.int32)
