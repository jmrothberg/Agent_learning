"""Select the MLX-LM scheduler once per request, identically on both ranks."""
import fcntl
import importlib
from functools import partial
from pathlib import Path


def active():
    # The coordinator checks a live flock. A dead batch cannot leave this on.
    with (Path(__file__).parent / "batch.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def flush_offsets(batch, mx):
    # Ergo's full attention has no RoPE. Nothing in its forward pass reads
    # BatchKVCache.offset, so the lazy chain of additions otherwise stays
    # alive as long as even one client remains in the continuous batch.
    batch._offset_steps = getattr(batch, "_offset_steps", 0) + 1
    if batch._offset_steps >= 64:
        mx.eval([cache.offset for cache in batch.prompt_cache])
        batch._offset_steps = 0


def install(server, mx, rank):
    # The distributed default initially polls only every 25 steps. A step
    # during prefill can include a full 1024-token chunk on both machines.
    server.TimeBudget = partial(server.TimeBudget, iterations=1, sync_frequency=4)
    foreground = False

    class AutoGenerator(server.ResponseGenerator):
        def _share_request(self, request):
            if request is not None and self._rank == 0:
                # Sent to the worker in MLX-LM's normal request broadcast.
                request[2].ergo_batch = active()
            return super()._share_request(request)

        def _is_batchable(self, args):
            return args.ergo_batch and super()._is_batchable(args)

        def _tokenize(self, tokenizer, request, args):
            nonlocal foreground
            options = args.chat_template_kwargs or {}
            foreground = not options.pop("_suite_request", False)
            return super()._tokenize(tokenizer, request, args)

        def _serve_single(self, request, stream):
            self.prompt_cache.single = True
            try:
                return super()._serve_single(request, stream)
            finally:
                self.prompt_cache.single = False

    class EditFirst(server.BatchGenerator):
        def insert_segments(self, *args, **kwargs):
            uids = super().insert_segments(*args, **kwargs)
            # MLX-LM tokenizes and inserts on one generation thread. Promote
            # the new edit ahead of waiting prompts without preempting a build.
            if foreground and len(self._unprocessed_sequences) > len(uids):
                self._unprocessed_sequences.rotate(len(uids))
            return uids

    server.ResponseGenerator = AutoGenerator
    server.BatchGenerator = EditFirst
    generation = importlib.import_module("mlx_lm.generate").GenerationBatch
    step = generation._step

    def step_together(batch):
        # MLX-LM pipelines one step ahead. Agree on the complete vector of
        # next tokens before either rank appends or tests any of them for EOS.
        result = step(batch)
        tokens = batch._next_tokens
        mx.eval(tokens, batch._next_logprobs)
        flush_offsets(batch, mx)
        chosen = tokens.astype(mx.int32) if rank == 0 else mx.zeros(tokens.shape, mx.int32)
        batch._next_tokens = mx.distributed.all_sum(chosen).astype(tokens.dtype)
        count = len(batch.uids)
        if rank == 0 and getattr(batch, "_logged_count", 0) != count:
            print(f"Ergo TP native batch · {count} active sequences", flush=True)
            batch._logged_count = count
        return result

    generation._step = step_together
