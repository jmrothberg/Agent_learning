"""Tensor parallel inference for the pinned MXFP4 Ergo architecture. Two JACCL ranks."""
import mlx.core as mx
from mlx_lm.models.cache import RotatingKVCache

# Capture before the server installs blocking control-plane collectives.
reduce_sum = mx.distributed.all_sum
TAPS = (1,16,31,46,61)

class Window(RotatingKVCache):
    """Keep time order, including across 512-token boundaries during verification."""
    def update_and_fetch(self, keys, values):
        return self._update_concat(keys, values)

    def trim(self, n):
        n = min(self.offset, n)
        if n:
            self.keys = self.keys[..., :-n, :]
            self.values = self.values[..., :-n, :]
            self._idx -= n
            self.offset -= n
        return n


def install(mod):
    rank = mx.distributed.init().rank()

    def shard(model, group):
        if group.size() != 2 or len(model.layers) != 64:
            raise ValueError('Expected the two-rank 64-layer Ergo checkpoint')
        def split(proj, axis):
            for name in ('weight','scales'):
                if name in proj:
                    x = proj[name]
                    if x.shape[axis] % 2:
                        raise ValueError(x.shape)
                    # Materialize each local shard so the full backing tensor can be freed.
                    proj[name] = mx.array(mx.split(x, 2, axis=axis)[rank])
        mx.set_cache_limit(2**31)
        mx.eval(model.model.embed_tokens.parameters(), model.lm_head.parameters())
        for i, layer in enumerate(model.layers):
            a = layer.self_attn
            for proj in (a.q_proj, a.k_proj, a.v_proj):
                split(proj, 0)
            split(a.o_proj, 1)
            a.n_heads //= 2
            a.n_kv_heads //= 2
            mlp = layer.mlp
            if isinstance(mlp, mod.MoE):
                split(mlp.experts.up_proj, 1)
                split(mlp.experts.down_proj, 2)
                mlp = mlp.shared_experts
            split(mlp.up_proj, 0)
            split(mlp.down_proj, 1)
            for gate in (layer.attention_residual_gate, layer.feedforward_residual_gate):
                w = gate.weight.astype(mx.float32)
                gate.g = mx.sigmoid(w)
                gate.r = mx.sqrt(1 + gate.g) * mx.exp(-0.5 * mx.logaddexp(w,0.0))
            mx.eval(layer.parameters())
            if i % 8 == 7 or i == 1:
                print(f'TP rank {rank}: {i+1}/64 layers, {mx.get_active_memory()/1e9:.1f} GB',flush=True)
                if mx.get_active_memory() > 385e9:
                    raise MemoryError('Tensor shard retained full weights')
        mx.clear_cache()

    attention = mod.Attention.__call__
    def attn(self, x, mask=None, cache=None):
        return reduce_sum(attention(self, x, mask, cache))

    dense = mod.DenseMLP.__call__
    def dense_tp(self,x):
        return reduce_sum(dense(self,x))

    def moe(self, x):
        # A single authoritative router avoids inconsistent top-k ties across GPUs.
        if rank == 0:
            ids, w = self.gate(x)
            routes = mx.concatenate([ids.astype(mx.float32), w],axis=-1)
        else:
            routes = mx.zeros((*x.shape[:-1], 2*self.gate.top_k), mx.float32)
        ids, w = mx.split(reduce_sum(routes), 2, axis=-1)
        ids = ids.astype(mx.uint32)
        y = self.experts(x, ids)
        shared = dense(self.shared_experts, x)
        # Normalize each expert AFTER summing its two partial down projections.
        y = reduce_sum(mx.concatenate([y,shared[...,None,:]],axis=-2))
        shared = self.shared_experts.norm(y[...,-1,:])
        y = self.experts.post_expert_norm(y[...,:-1,:],ids)
        w = w.astype(x.dtype).astype(mx.float32)
        return (y*w[...,None]).sum(axis=-2).astype(x.dtype) + shared

    # ExpertNorm must run on the combined output. Keep the original modules
    # registered for strict loading, and only replace the forward calculation.
    def partial(self, x, inds):
        x = mx.expand_dims(x, (-2,-3))
        sort = inds.size >= 64
        if sort:
            x, idx, inv = mod._gather_sort(x, inds)
        else:
            idx = inds
        up = self.up_proj(x, idx, sorted_indices=sort)
        y = self.down_proj(mod.relu2(up), idx, sorted_indices=sort)
        if sort:
            y = mod._scatter_unsort(y,inv,inds.shape)
        return y.squeeze(-2)

    mod.Model.shard = shard
    mod.Attention.__call__ = attn
    mod.DenseMLP.__call__ = dense_tp
    mod.MoE.__call__ = moe
    mod.Experts.__call__ = partial
    mod.ResidualGate.__call__ = lambda self, branch, residual: self.g*branch + self.r*residual
    mod.RotatingKVCache = Window


def forward(model, tokens, cache, capture=True, prefill=False, last=False):
    from mlx_lm.models.base import create_attention_mask
    m = model.model
    h = m.embed_tokens(tokens[None]).astype(mx.float32)
    masks, features = {}, []
    for i,(layer,c) in enumerate(zip(m.layers,cache,strict=True)):
        sliding = layer.self_attn.is_sliding
        if sliding not in masks:
            masks[sliding] = create_attention_mask(h,c,window_size=512 if sliding else None)
        h = layer(h,masks[sliding],c)
        if capture and i in TAPS:
            features.append(h.astype(mx.bfloat16))
    if prefill:
        mx.eval(h, features)
        return None, features
    if last:
        h = h[:,-1:]
    return model.lm_head(m.norm(h).astype(mx.bfloat16))[0], features
