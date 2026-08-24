"""Multi-encoder support: pooling, sequence limits, index isolation.

Every failure guarded here is silent — no exception, just worse vectors, which
would then be misattributed to the model rather than to the harness.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from arabic_legal_rag import config as C
from arabic_legal_rag.embeddings import MODEL_SPECS, pool, spec_for

GATE = "Omartificial-Intelligence-Space/GATE-AraBert-v1"
MATRYOSHKA = "Omartificial-Intelligence-Space/Arabic-all-nli-triplet-Matryoshka"


def test_bge_uses_cls_and_gate_uses_mean():
    """GATE's 1_Pooling/config.json sets pooling_mode_mean_tokens."""
    assert spec_for("BAAI/bge-m3")["pooling"] == "cls"
    assert spec_for(GATE)["pooling"] == "mean"


def test_unknown_model_defaults_to_mean_not_cls():
    """Assuming CLS for an unknown sentence-transformer degrades silently."""
    assert spec_for("some/unseen-model")["pooling"] == "mean"


def test_sequence_limits_match_each_model():
    assert spec_for("BAAI/bge-m3")["max_length"] == 768
    assert spec_for(GATE)["max_length"] == 512
    # Trained on short NLI triplets; 87.7% of corpus chunks exceed this.
    assert spec_for(MATRYOSHKA)["max_length"] == 128


def test_every_registered_spec_is_well_formed():
    for name, spec in MODEL_SPECS.items():
        assert spec["pooling"] in {"cls", "mean"}, name
        assert spec["max_length"] > 0, name


def test_mean_pooling_ignores_padding():
    """The whole point of mask-aware pooling."""
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [99.0, 99.0]]])
    mask = torch.tensor([[1, 1, 0]])
    got = pool(hidden, mask, "mean")
    assert torch.allclose(got, torch.tensor([[2.0, 2.0]]))


def test_mean_pooling_is_unaffected_by_extra_padding():
    """Same sequence, more padding, identical vector — otherwise a chunk's
    embedding would depend on which batch it happened to land in."""
    h = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    m = torch.tensor([[1, 1]])
    padded_h = torch.cat([h, torch.full((1, 3, 2), 7.0)], dim=1)
    padded_m = torch.tensor([[1, 1, 0, 0, 0]])
    assert torch.allclose(pool(h, m, "mean"), pool(padded_h, padded_m, "mean"))


def test_cls_pooling_takes_first_token():
    hidden = torch.tensor([[[5.0, 6.0], [1.0, 1.0]]])
    mask = torch.tensor([[1, 1]])
    assert torch.allclose(pool(hidden, mask, "cls"), torch.tensor([[5.0, 6.0]]))


def test_gate_index_is_isolated_from_bge_index():
    """A shared directory would overwrite 2 hours of embeddings."""
    assert C.IMPROVED_GATE.index_dir != C.IMPROVED.index_dir
    assert "GATE-AraBert-v1" in C.IMPROVED_GATE.index_dir.name


def test_gate_reuses_the_same_chunks():
    """Only the encoder changes, so the comparison isolates it."""
    assert C.IMPROVED_GATE.chunks_path == C.IMPROVED.chunks_path
    assert C.IMPROVED_GATE.chunk == C.IMPROVED.chunk
    assert C.IMPROVED_GATE.retrieval == C.IMPROVED.retrieval


def test_contextual_and_gate_variants_do_not_collide():
    dirs = {
        C.IMPROVED.index_dir,
        C.IMPROVED_CONTEXTUAL.index_dir,
        C.IMPROVED_GATE.index_dir,
        C.BASELINE.index_dir,
    }
    assert len(dirs) == 4
