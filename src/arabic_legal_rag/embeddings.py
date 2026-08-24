"""bge-m3 dense embeddings.

Loaded through plain ``transformers`` rather than ``sentence-transformers``:
bge-m3's dense vector is defined as the CLS hidden state, L2-normalised, which
is four lines of code, and going direct means full control over batching,
padding and dtype — the things that actually decide whether 42k chunks embed in
15 minutes or 50 on a 6GB card.

**VRAM plan (the open question from the spec, answered).** bge-m3 is
XLM-R-large, 568M params — about 1.1GB in fp16, ~2.5GB peak with activations at
batch 16. Qwen2.5-7B at Q4_K_M is ~4.7GB. Together they do *not* fit in 6GB. The
resolution is that they never need to be resident simultaneously: indexing is a
batch job that runs to completion before any generation happens, and at query
time only a single short query is embedded, which is fast enough on CPU. So the
default is GPU for corpus encoding, CPU for query encoding, and Ollama keeps the
GPU to itself during agent runs. Override with ``ALR_EMBED_DEVICE``.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from . import config as C

DEFAULT_MAX_LENGTH = 768
#: Measured sweet spot on a 6GB card in fp32 — see ``should_use_fp16``.
DEFAULT_BATCH_SIZE = 8

#: How each supported model turns token states into one vector, and how much
#: text it can see. **Getting either wrong degrades silently** — there is no
#: error, just worse vectors, which would then be misread as "that model is bad
#: on Arabic legal text".
#:
#: bge-m3 defines its dense vector as the CLS state. The AraBERT-family models
#: published by Omartificial-Intelligence-Space are sentence-transformers
#: checkpoints whose ``1_Pooling/config.json`` sets ``pooling_mode_mean_tokens``
#: — CLS-pooling them reads a token that was never trained to summarise the
#: sequence.
#:
#: ``max_length`` is each model's own limit, not a preference. Measured over
#: 3,000 corpus chunks, GATE truncates 0.7% of them (AraBERT's Arabic-specific
#: 64k vocab is *more* compact on this text than XLM-R: median 159 tokens
#: against 208), while the NLI-Matryoshka model at its trained length of 128
#: truncates **87.7%** — it was fitted on short sentence triplets, and feeding
#: it 250-token statutes discards most of nearly every chunk.
MODEL_SPECS: dict[str, dict] = {
    "BAAI/bge-m3": {"pooling": "cls", "max_length": 768},
    "Omartificial-Intelligence-Space/GATE-AraBert-v1": {
        "pooling": "mean", "max_length": 512,
    },
    "Omartificial-Intelligence-Space/GATE-AraBert-v0": {
        "pooling": "mean", "max_length": 512,
    },
    "Omartificial-Intelligence-Space/Arabic-all-nli-triplet-Matryoshka": {
        "pooling": "mean", "max_length": 128,
    },
}


def pool(hidden, attention_mask, mode: str):
    """Reduce token states to one vector per sequence.

    Mean pooling is mask-aware on purpose. Batches are padded to their own
    longest member, so averaging padding in would corrupt short sequences most —
    and on this corpus the short chunks are 20-token articles sharing a batch
    with 640-token ones. An unmasked mean would damage exactly the provisions
    the retriever already ranks worst.
    """
    if mode == "cls":
        return hidden[:, 0]
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def spec_for(model_name: str) -> dict:
    """Pooling and length for a model, defaulting to the safer mean pooling.

    Mean is the default for unknown checkpoints because it is what
    sentence-transformers models overwhelmingly use; assuming CLS for an unknown
    model is the failure mode that produces plausible-looking but degraded
    vectors.
    """
    return MODEL_SPECS.get(model_name, {"pooling": "mean", "max_length": 512})


def should_use_fp16(device: str) -> bool:
    """Whether half precision is actually *faster* on this device.

    Normally "use fp16 on GPU" is free performance, so this function looks like
    over-thinking. It is not, and the numbers are worth keeping in the repo.
    Benchmarked here on 256 chunks, GTX 1660 Ti:

        fp16, batch  8  →   4.1 chunks/s
        fp16, batch 32  →   3.6 chunks/s
        fp32, batch  8  →  17.6 chunks/s   ← 4.3x faster
        fp32, batch 32  →  14.5 chunks/s

    The cause is the card: the GTX 16-series is Turing TU116, the one Turing
    variant Nvidia shipped *without* tensor cores. Half-precision GEMMs fall
    back to slow paths while still paying conversion overhead, so fp16 is a
    sizeable net loss. Blindly setting fp16 because "it's a GPU" would have
    turned a 40-minute indexing run into three hours.

    Tensor cores are assumed present on compute capability >= 7.0 *except* on
    the GeForce GTX 16xx line, which is the documented TU116 exception.
    """
    if not device.startswith("cuda"):
        return False
    import torch

    major, _ = torch.cuda.get_device_capability()
    if major < 7:
        return False
    name = torch.cuda.get_device_name(0)
    return "GTX 16" not in name


def resolve_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    env = os.getenv("ALR_EMBED_DEVICE")
    if env:
        return env
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    """Encodes text to L2-normalised bge-m3 dense vectors."""

    def __init__(
        self,
        model_name: str = C.EMBED_MODEL,
        device: str | None = None,
        max_length: int | None = None,
        fp16: bool | None = None,
        pooling: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        spec = spec_for(model_name)
        self.model_name = model_name
        self.device = resolve_device(device)
        self.pooling = pooling or spec["pooling"]
        # Never exceed the model's own limit: asking for more positions than it
        # has produces an index error at best and nonsense at worst.
        self.max_length = min(max_length or spec["max_length"], spec["max_length"])
        self.fp16 = should_use_fp16(self.device) if fp16 is None else fp16

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.float16 if self.fp16 else torch.float32
        )
        self.model.to(self.device).eval()
        self._torch = torch

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    def encode(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        show_progress: bool = False,
        sort_by_length: bool = True,
    ) -> np.ndarray:
        """Encode texts. Returns ``(n, dim)`` float32, rows L2-normalised.

        Texts are sorted by length before batching and restored afterwards.
        With a corpus whose chunk lengths range from 20 to 640 tokens, padding
        every batch to its own longest member instead of the global maximum is
        the difference between mostly-computing and mostly-padding.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        torch = self._torch
        order = (
            sorted(range(len(texts)), key=lambda i: len(texts[i]))
            if sort_by_length
            else list(range(len(texts)))
        )
        out = np.zeros((len(texts), self.dim), dtype=np.float32)

        iterator = range(0, len(order), batch_size)
        if show_progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc=f"embed[{self.device}]", unit="batch")

        with torch.inference_mode():
            for start in iterator:
                idx = order[start : start + batch_size]
                batch = [texts[i] for i in idx]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**enc).last_hidden_state
                vec = pool(hidden, enc["attention_mask"], self.pooling)
                vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
                out[idx] = vec.float().cpu().numpy()

        return out

    def encode_query(self, query: str) -> np.ndarray:
        """Single-query encode. bge-m3 needs no instruction prefix."""
        return self.encode([query], batch_size=1, sort_by_length=False)[0]

    def unload(self) -> None:
        """Free VRAM so Ollama can have the GPU back."""
        del self.model
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()


@lru_cache(maxsize=2)
def get_embedder(
    device: str | None = None,
    max_length: int | None = None,
    model_name: str = C.EMBED_MODEL,
) -> Embedder:
    """Process-wide cached embedder — loading XLM-R-large twice is 2.2GB wasted.

    Keyed on ``model_name`` too, so a run comparing two embedders does not serve
    the second one's queries from the first one's weights.
    """
    return Embedder(model_name=model_name, device=device, max_length=max_length)
