"""Distributed sampling for Ergo. All proposals are verified by the full model."""
import importlib, os
import time
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.sample_utils import greedy_sampler
from ergo_tp import forward

root = Path(__file__).resolve().parent
rank = int(os.environ['MLX_RANK'])
network = None

class PrefixCache(LRUPromptCache):
    # Native rotating caches and DSpark verification windows cannot mix.
    single = False

    def insert_cache(self, model, tokens, prompt_cache, **kwargs):
        # The final sampled token hasn't passed through the target yet.
        length = prompt_cache[0].offset
        if length and length <= len(tokens) and all(c.offset == length for c in prompt_cache):
            super().insert_cache((self.single, model), tokens[:length], prompt_cache, **kwargs)

    def fetch_nearest_cache(self, model, tokens):
        cache, rest = super().fetch_nearest_cache((self.single, model), tokens)
        if cache and not rest:
            if not all(c.is_trimmable() for c in cache):
                return None, tokens
            for c in cache:
                c.trim(1)
            return cache,tokens[-1:]
        return cache,rest

def install(server):
    global network
    if rank == 0 and not (root/'disable-dspark').exists():
        try:
            from ergo_draft import DSpark
            network = DSpark()
        except Exception as exc:
            print('DSpark unavailable, using target only:',repr(exc),flush=True)
    server.LRUPromptCache = PrefixCache
    importlib.import_module('mlx_lm.generate').generate_step = generate_step

def broadcast(x, n):
    return mx.distributed.all_sum(x if not rank else mx.zeros(n,mx.int32)).tolist()

def generate_step(prompt, model, stream, *, max_tokens, sampler=None, logits_processors=None,
                  prompt_cache=None, prompt_progress_callback=None, prefill_step_size=1024,
                  input_embeddings=None, kv_bits=None, **kwargs):
    if input_embeddings is not None or kv_bits is not None:
        raise ValueError('Ergo requires text and native KV precision')
    with mx.stream(stream):
        yield from decode(prompt, model, max_tokens, sampler or greedy_sampler,
                          logits_processors, prompt_cache or model.make_cache(),
                          prompt_progress_callback or (lambda *_: None), prefill_step_size)

def decode(prompt,model,limit,sample,processors,cache,progress,step):
    start = time.monotonic()
    prefix = cache[0].offset
    size = prompt.size
    if not size:
        raise ValueError('Empty Ergo input')
    k = mx.distributed.all_sum(7 if network and limit != 1 and not (root/'disable-dspark').exists() else 0).item()
    draft = network.start(model,prefix) if network and k else None
    saved = getattr(cache[0],'draft_kv',None)
    if draft and saved and saved[0] == prefix:
        draft.kv = saved[1]
    cache[0].draft_kv = None
    def extend(features,count):
        nonlocal draft
        if draft:
            try:
                draft.extend(features,count)
            except Exception as exc:
                print('DSpark context failed, using target only:',repr(exc),flush=True)
                draft = None

    progress(0,size)
    i = 0
    while size-i > step:
        _, features = forward(model,prompt[i:i+step],cache,draft is not None,True)
        extend(features,step)
        i += step
        progress(i,size)


    def choose(logits,history,inputs):
        if processors:
            rows = []
            for j in range(len(logits)):
                past = mx.concatenate([history,inputs[:j+1]])
                row = logits[j:j+1]
                for processor in processors:
                    row = processor(past,row)
                rows.append(row)
            logits = mx.concatenate(rows)
        lp = logits - mx.logsumexp(logits,axis=-1,keepdims=True)
        mx.eval(lp)
        chosen = broadcast(sample(lp).astype(mx.int32) if not rank else None,len(lp))
        return chosen,lp

    logits,features = forward(model,prompt[i:],cache,draft is not None,last=True)
    extend(features,size-i)
    history = prompt if processors else None
    chosen,lp = choose(logits[-1:],prompt[:-1],prompt[-1:])
    progress(size,size)
    anchor = chosen[0]
    emitted, tried, hits, blocks = 1,0,0,0
    mark = time.monotonic()
    if not rank:
        print(f'Ergo TP prefill: {size} new, {prefix} cached, {size/(mark-start):.1f} tok/s, DSpark k={k}',flush=True)
    try:
        yield anchor,lp[0]
        while limit < 0 or emitted < limit:
            n = min(k,limit-emitted-1) if limit >= 0 else k
            prop = []
            if n:
                proposals = None
                if not rank:
                    try:
                        if draft is None:
                            raise ValueError('No draft state')
                        proposals = draft.propose(anchor,n)
                        mx.eval(proposals)
                    except Exception as exc:
                        print('DSpark stopped, continuing target only:',repr(exc),flush=True)
                        proposals = mx.full((n,),-1,mx.int32)
                prop = broadcast(proposals,n)
                if prop[0] == -1:
                    prop,n,k,draft = [],0,0,None
            inputs = mx.array([anchor]+prop)
            logits,features = forward(model,inputs,cache,draft is not None)
            chosen,lp = choose(logits,history,inputs)
            count = 1
            for p,t in zip(prop,chosen):
                if p != t:
                    break
                count += 1
            # Only the matching prefix is valid. The first mismatch is a new
            # target sample and is the anchor for the next round.
            rejected = len(inputs)-count
            if rejected:
                for c in cache:
                    c.trim(rejected)
            if processors:
                history = mx.concatenate([history,inputs[:count]])
            extend(features,count)
            blocks += 1
            hits += count-1
            tried += n
            if blocks == 12 and hits < 12:
                k = min(k,3)
            if blocks == 32 and hits < 16:
                k,draft = 0,None
            anchor = chosen[count-1]
            for j in range(count):
                emitted += 1
                if not rank and emitted % 256 == 0:
                    print(f'Ergo TP decode: {emitted} tokens, {(emitted-1)/(time.monotonic()-mark):.1f} tok/s, DSpark {hits}/{tried}',flush=True)
                yield chosen[j],lp[j]
    finally:
        # The server may stop mid-block at EOS or a configured stop word.
        extra = cache[0].offset - (prefix + size + emitted - 1)
        if extra > 0:
            for c in cache:
                c.trim(extra)
        if draft and draft.offset == cache[0].offset:
            cache[0].draft_kv = (draft.offset,draft.kv)
        if not rank:
            print(f'Ergo TP done: {emitted} tokens, {(emitted-1)/max(time.monotonic()-mark,1e-6):.1f} tok/s, DSpark {hits}/{tried}',flush=True)
