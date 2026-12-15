"""Isolated MLX-LM 0.32.2 adapter for ale-che's exact Ergo checkpoint."""
import hashlib, importlib.util, json, os, sys
from pathlib import Path
from importlib.metadata import version

# Keep both large weight sets resident across distributed requests.
os.environ.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "100")
os.environ.setdefault("MLX_RESIDENCY_SET_MAX_PCT", "1")
import mlx.core as mx
from mlx_lm import server, utils

rank = int(os.environ.get('MLX_RANK', '0'))
root = (Path.home()/'MLX_Models')/'Ergo-mlx-mxfp4'
if (version('mlx'), version('mlx-lm')) != ('0.32.5','0.32.2'):
    raise RuntimeError('This launcher targets MLX 0.32.5 and MLX-LM 0.32.2')
source = root/'ergo.py'
if hashlib.sha256(source.read_bytes()).hexdigest() != '1a8c94f9c47bb9d2a26d9d899fcaa28ef97ad8cf36306f34e78df46ed5c2e34a':
    raise ValueError('Unexpected Ergo architecture file')
spec = importlib.util.spec_from_file_location('mlx_lm.models.ergo',source)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

def parse_call(text, tools):
    data = json.loads(text.strip())
    if not isinstance(data,dict) or not isinstance(data.get('name'),str):
        raise ValueError('Missing function name')
    args = data.get('arguments',{})
    if isinstance(args,str):
        args = json.loads(args)
    if not isinstance(args,dict):
        raise ValueError('Invalid function arguments')
    return dict(name=data['name'],arguments=args)

def configure(tok):
    # MLX-LM does not autodetect Ergo's native control tokens in this version.
    for n, name in enumerate(('think_start','think_end','tool_call_start','tool_call_end'),1):
        tag = f'<ctrl{n}>'
        ids = tuple(tok.encode(tag,add_special_tokens=False))
        if len(ids)!=1:
            raise ValueError(tag)
        setattr(tok,'_'+name,tag)
        setattr(tok,'_'+name+'_tokens',ids)
    tok._tool_parser = parse_call
    tok.add_eos_token('<ctrl100>')
    tok.add_eos_token('<eos>')
    return tok

def validate():
    config = utils.load_config(root)
    cls, params = utils._get_classes(config)
    assert cls is module.Model and params.from_dict(config).num_hidden_layers == 64
    tok = configure(utils.load_tokenizer(root,{'trust_remote_code':False},eos_token_ids=[1,248]))
    assert {1,248} <= set(tok.eos_token_ids)
    assert tok.has_tool_calling and tok.has_thinking
    tools=[dict(type='function',function=dict(name='check_setup',description='metadata',parameters={'type':'object','properties':{}}))]
    ids=tok.apply_chat_template([dict(role='user',content='')],tools=tools,add_generation_prompt=True,enable_thinking=True)
    assert ids[-1]==8 and 'check_setup' in tok.decode(ids)
    server.make_text_state_machine(tok)
    print('Rank',rank,'architecture, 64 layers, tokenizer, thinking and tool delimiters verified. No weights loaded.')

def synchronize_control():
    """Finish local GPU work before each cross-Mac operation.

    Keep control messages and startup waits out of GPU command buffers.
    Tensor reductions in ergo_tp use the original GPU collective.
    """
    import functools

    def synchronized(op):
        @functools.wraps(op)
        def call(x, *args, **kwargs):
            if isinstance(x, mx.array):
                mx.eval(x)
            kwargs["stream"] = mx.cpu
            result = op(x, *args, **kwargs)
            mx.eval(result)
            return result
        return call

    for name in ("send", "recv_like", "all_gather", "all_sum"):
        setattr(mx.distributed, name, synchronized(getattr(mx.distributed, name)))


class Provider(server.ModelProvider):
    def __init__(self,args):
        super().__init__(args)
        self._model_map['Ergo']=str(root)
    def _load(self, model_path, adapter_path=None, draft_model_path=None):
        if str(model_path)!=str(root) or adapter_path or draft_model_path:
            raise ValueError('This server only serves Ergo')
        super()._load(model_path)
        configure(self.tokenizer)
        if not self.is_batchable:
            raise RuntimeError("Ergo caches do not support native MLX-LM batching")
        mx.distributed.all_sum(1)
        print(f'Rank {rank} ready, layers 0 through 63 (tensor parallel) · adaptive batching · bounded offsets',flush=True)

if __name__=='__main__':
    if '--metadata' in sys.argv:
        validate()
    else:
        group=mx.distributed.init()
        if group.size()!=2 or group.rank()!=rank:
            raise RuntimeError('Ergo requires both Macs')
        mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
        print(f'Loading Ergo on rank {rank}',flush=True)
        import ergo_tp, ergo_decode, ergo_batch
        ergo_tp.install(module)
        synchronize_control()
        ergo_decode.install(server)
        ergo_batch.install(server, mx, rank)
        server.ModelProvider=Provider
        sys.argv = ['ergo','--model',str(root),'--host','127.0.0.1','--port','8083',
            '--temp','1.0','--top-p','0.99','--prompt-cache-size','2','--prefill-step-size','1024',
            '--decode-concurrency','7','--prompt-concurrency','1','--max-tokens','32768']
        server.main()
