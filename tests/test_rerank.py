"""Cross-encoder reranking: batching must not affect scores."""

from __future__ import annotations

from arabic_legal_rag.retrieval.rerank import CrossEncoderReranker

def test_length_sorted_batching_does_not_change_scores():
    """Grouping by length is pure scheduling.

    A cross-encoder logit depends only on its own (query, passage) pair, never on
    which other passages shared its batch. If this ever fails, the reranker has
    developed a batch dependency and every cached score is suspect.
    """
    import numpy as np

    class FakeTokenizer:
        def __call__(self, queries, passages, **kw):
            n = len(passages)
            width = max(len(p) for p in passages)
            class Enc(dict):
                def to(self, _device):
                    return self
                def pop(self, k, d=None):
                    return dict.pop(self, k, d)
            return Enc(
                input_ids=[[len(p)] * width for p in passages],
                attention_mask=[[1] * width for _ in range(n)],
            )

    class FakeModel:
        """Scores each passage by its own length — order-independent by design."""
        class config:
            type_vocab_size = 2

        def __call__(self, **enc):
            import types

            import torch
            vals = [float(row[0]) for row in enc["input_ids"]]
            out = types.SimpleNamespace()
            out.logits = torch.tensor(vals).reshape(-1, 1)
            return out

    rr = CrossEncoderReranker.__new__(CrossEncoderReranker)
    rr.tokenizer = FakeTokenizer()
    rr.model = FakeModel()
    rr.max_length = 512
    rr.device = "cpu"

    import torch as _real_torch
    rr._torch = _real_torch

    passages = ["x" * n for n in (500, 12, 300, 8, 190, 640, 55)]
    unsorted = rr.score("q", passages, batch_size=3, sort_by_length=False)
    sorted_ = rr.score("q", passages, batch_size=3, sort_by_length=True)

    assert np.array_equal(unsorted, sorted_)
    # And each score still belongs to its own passage.
    assert list(sorted_) == [float(len(p)) for p in passages]
