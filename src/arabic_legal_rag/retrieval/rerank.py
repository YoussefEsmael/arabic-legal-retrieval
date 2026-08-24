"""Cross-encoder reranking.

The retrieval arms score a query against a *precomputed* chunk representation —
the chunk never sees the query. A cross-encoder does the opposite: it reads
query and chunk jointly and emits one relevance logit. That is strictly more
informative and far too expensive to run over 42k chunks, which is exactly why
it goes last, over ~30 fused candidates.

Model choice: ``BAAI/bge-reranker-base`` is XLM-RoBERTa-base, genuinely
multilingual, and already in the local HF cache. ``bge-reranker-v2-m3`` is
stronger on Arabic but is a 2.2GB download and a much heavier forward pass on a
6GB card — a fair trade to revisit if reranking turns out to be the bottleneck
in the eval rather than a fixed cost.

The reranker's logits also become the guardrail's confidence signal, because
unlike RRF scores (which depend only on ranks, and so are near-identical for
every query) a cross-encoder logit is an absolute judgement about *this* pair —
the only score in the pipeline with a stable, thresholdable meaning.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import config as C
from ..embeddings import resolve_device, should_use_fp16


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = C.RERANK_MODEL,
        device: str | None = None,
        max_length: int = 512,
        fp16: bool | None = None,
        quantize: bool | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = resolve_device(device)
        self.max_length = max_length
        self.fp16 = should_use_fp16(self.device) if fp16 is None else fp16

        # ``trust_remote_code`` for checkpoints shipping a custom architecture —
        # gte-multilingual-reranker declares ``NewForSequenceClassification``,
        # which transformers cannot instantiate without it. Retried rather than
        # always-on so the default path stays code-execution-free.
        #
        # dtype is applied via ``.to()`` *after* loading, not as a
        # ``torch_dtype=`` kwarg to ``from_pretrained``. That kwarg is forwarded
        # into config construction, and jina-reranker-v2's custom config does
        # ``hasattr(torch, torch_dtype)`` expecting a *string* like "float16" —
        # passing the actual ``torch.dtype`` object breaks a hasattr() call deep
        # inside jina's own code, several frames below anything of ours. Standard
        # HF configs accept either form; not every custom one does, so casting
        # afterward is the version that works everywhere.
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        except (ValueError, KeyError, ImportError, TypeError):
            # ValueError: "this repo needs trust_remote_code=True" (gte, jina).
            # ImportError: custom code needs a package we don't have (jina needs
            # einops). TypeError: transformers silently fell back to a *standard*
            # architecture class against a *custom* config carrying fields that
            # class does not expect (also jina, when trust_remote_code is absent).
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, trust_remote_code=True
            )
        dtype = torch.float16 if self.fp16 else torch.float32
        self.model.to(self.device, dtype=dtype).eval()
        self._torch = torch
        self.quantized = False

        # INT8 dynamic quantisation — available, **off by default, measured**.
        #
        # Built to rescue the CPU-only deployment, where reranking 15 candidates
        # costs 25.3s against 2.0s on GPU. It does not rescue it:
        #
        #   fp32 CPU  28.6s
        #   int8 CPU  16.8s   1.71x
        #
        # 16.8s is still far outside interactive range, so the speedup buys
        # nothing that matters. Worse, it is not free: scores shift by up to
        # **1.615** (mean 0.689) and the candidate ordering changes. The
        # confidence gate thresholds the *absolute* logit, and its entire
        # separation margin — answerable min -2.65 against out-of-scope max
        # -4.26 — is about 1.6. A shift that size could invert the guardrail
        # silently.
        #
        # So it stays opt-in. Anyone enabling it must recalibrate the gate
        # against the quantised model, which ``guardrail_is_calibrated()`` will
        # not catch because the model *name* is unchanged.
        if quantize is None:
            quantize = False
        if quantize and self.device == "cpu":
            try:
                self.model = torch.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
                self.quantized = True
            except Exception:
                # A missing quantisation backend should give a slow demo, not a
                # broken one.
                self.quantized = False

    def score(
        self,
        query: str,
        passages: list[str],
        batch_size: int = 16,
        sort_by_length: bool = True,
    ) -> np.ndarray:
        """Relevance logits, one per passage. Higher is more relevant.

        Passages are grouped by length before batching, then scattered back into
        the caller's order. Each batch pads to its own longest member, so mixing
        a 640-token chunk with short articles makes every pair in that batch cost
        as much as the longest: measured on this corpus, **51% of the tokens the
        cross-encoder computed were padding** (``reports/latency_profile.md``),
        and reranking is 92.7% of query latency.

        This changes no score. A cross-encoder logit depends only on its own
        (query, passage) pair, never on batch composition, so grouping is pure
        scheduling — the embedder has always done this and the reranker simply
        never did.
        """
        if not passages:
            return np.zeros(0, dtype=np.float32)

        torch = self._torch
        out = np.zeros(len(passages), dtype=np.float32)
        order = (
            sorted(range(len(passages)), key=lambda i: len(passages[i]))
            if sort_by_length
            else list(range(len(passages)))
        )
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                batch = [passages[i] for i in idx]
                enc = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                # Sequence-pair tokenization sets token_type_ids to 1 for the
                # second segment. gte-multilingual-reranker's config declares
                # type_vocab_size=1 — its token-type embedding table has room
                # for only index 0 — so that 1 is an out-of-bounds lookup deep
                # inside its custom forward, surfacing as an opaque CUDA
                # assertion rather than a Python exception. Any model this
                # single-segment must not receive token_type_ids at all; HF
                # forward() defaults to an all-zeros tensor when it's absent.
                type_vocab_size = getattr(self.model.config, "type_vocab_size", 2)
                if type_vocab_size <= 1:
                    enc.pop("token_type_ids", None)
                logits = self.model(**enc).logits.view(-1).float().cpu().numpy()
                # Scatter back to the caller's ordering — the caller indexes
                # these against its own candidate list.
                for slot, value in zip(idx, logits):
                    out[slot] = value
        return out

    def unload(self) -> None:
        del self.model
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()


@lru_cache(maxsize=2)
def get_reranker(
    model_name: str = C.RERANK_MODEL, device: str | None = None
) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model_name, device=device)
