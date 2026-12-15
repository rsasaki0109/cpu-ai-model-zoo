"""Character / byte / subword language modelling.

Metric: validation bits per character (byte for TinyStories), lower is better. Subword
tasks divide the summed token NLL by the number of bytes the target tokens cover, so
``val_bpc`` is comparable across tokenisations."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..data.text import BPECorpus, ByteCorpus, CharCorpus, load_tinyshakespeare, load_tinystories, make_synthetic_text
from ..registry import register_task
from .base import Task


class CharLM(Task):
    kind = "lm"
    metric = "val_bpc"
    higher_is_better = False
    default_recipe = {"optimizer": "adamw", "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32,
                      "warmup": 0.05, "grad_clip": 1.0}

    def setup(self):
        if self.name == "tinystories":
            self.corpus = ByteCorpus(*load_tinystories())
        elif self.name.startswith("tinystories_bpe"):
            default = {"tinystories_bpe4k": 4096, "tinystories_bpe8k": 8192}.get(self.name, 1024)
            self.corpus = BPECorpus(*load_tinystories(), vocab_size=self.kwargs.get("vocab_size", default))
        else:
            text = load_tinyshakespeare() if self.name == "tinyshakespeare" else make_synthetic_text(seed=self.seed)
            self.corpus = CharCorpus(text)
        self.seq_len = self.kwargs.get("seq_len", 128)
        # fixed, deterministic evaluation windows (shared by every model, including n-grams)
        n_eval = self.kwargs.get("n_eval_windows", 256)
        val = self.corpus.val
        g = torch.Generator().manual_seed(1234)
        starts = torch.randint(0, len(val) - self.seq_len - 1, (n_eval,), generator=g)
        self.eval_windows = torch.stack([val[s:s + self.seq_len + 1] for s in starts.tolist()])
        return self

    def spec(self):
        if not hasattr(self, "_counts"):  # training token frequencies (adaptive softmax heads)
            self._counts = torch.bincount(self.corpus.train.long(), minlength=self.corpus.vocab_size)
        return {"vocab_size": self.corpus.vocab_size, "seq_len": self.seq_len, "task": self.name,
                "token_counts": self._counts}

    def sample_batch(self, batch_size, gen, train=True):
        data = self.corpus.train if train else self.corpus.val
        starts = torch.randint(0, len(data) - self.seq_len - 1, (batch_size,), generator=gen)
        idx = starts[:, None] + torch.arange(self.seq_len + 1)[None]
        w = data[idx]
        return w[:, :-1], w[:, 1:]

    def loss(self, model, batch, recipe):
        if hasattr(model, "loss"):
            return model.loss(batch, recipe)
        x, y = batch
        head = getattr(model, "head", None)
        if getattr(head, "fused_loss", False):  # e.g. AdaptiveHead: the head returns the loss itself
            with head.targets(y):
                return model(x), {}
        logits = model(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)), {}

    @torch.inference_mode()
    def evaluate(self, model, recipe, bs: int = 64):
        if hasattr(model, "eval"):
            model.eval()
        if hasattr(model, "eval_nll"):
            nll = model.eval_nll(self.eval_windows)
        else:
            tot, n = 0.0, 0
            for i in range(0, len(self.eval_windows), bs):
                w = self.eval_windows[i:i + bs]
                logits = model(w[:, :-1])
                tot += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), w[:, 1:].reshape(-1), reduction="sum"))
                n += w[:, 1:].numel()
            nll = tot / n
        out = {"val_loss": nll, "val_bpc": nll / math.log(2)}
        tb = getattr(self.corpus, "token_bytes", None)
        if tb is not None:  # subword: bits per byte of text covered by the target tokens
            n_tok = self.eval_windows[:, 1:].numel()
            n_bytes = int(tb[self.eval_windows[:, 1:]].sum())
            out["val_bits_per_token"] = nll / math.log(2)
            out["val_bpc"] = nll * n_tok / n_bytes / math.log(2)
            out["bytes_per_token"] = n_bytes / n_tok
        if hasattr(model, "generate"):
            prompt = self.corpus.encode({"tinyshakespeare": "ROMEO:\n"}.get(self.name, "Once upon a time" if self.name.startswith("tinystories") else "the cat"))
            ids = model.generate(prompt[None], 120, generator=torch.Generator().manual_seed(0))
            out["sample"] = self.corpus.decode(ids[0].tolist())
        return out

    @torch.inference_mode()
    def extra_measure(self, model, n_new: int = 64, prompt_len: int = 64, repeats: int = 3):
        """Streaming generation cost: ms per generated token at batch 1 on one thread (prefill excluded)."""
        if not hasattr(model, "generate"):
            return {}
        import time

        prev = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            prompt = self.eval_windows[:1, :prompt_len]
            g = torch.Generator().manual_seed(0)

            def t(n):
                best = float("inf")
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    model.generate(prompt, n, generator=g)
                    best = min(best, time.perf_counter() - t0)
                return best

            t(4)  # warm-up
            return {"gen_ms_per_token": max(0.0, (t(n_new) - t(0)) / n_new * 1000)}
        finally:
            torch.set_num_threads(prev)

    def example_input(self, batch_size):
        return (self.eval_windows[:batch_size, :-1].clone(),)


register_task("tinyshakespeare")(type("Task_tinyshakespeare", (CharLM,), {}))
register_task("synthetic_text")(type("Task_synthetic_text", (CharLM,), {}))
register_task("tinystories")(type("Task_tinystories", (CharLM,), {}))


class _TinyStoriesBPE(CharLM):
    recipe_alias = "tinystories"


register_task("tinystories_bpe")(type("Task_tinystories_bpe", (_TinyStoriesBPE,), {}))
register_task("tinystories_bpe4k")(type("Task_tinystories_bpe4k", (_TinyStoriesBPE,), {}))
register_task("tinystories_bpe8k")(type("Task_tinystories_bpe8k", (_TinyStoriesBPE,), {}))
