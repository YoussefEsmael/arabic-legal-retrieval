"""One source of truth for the shipped configuration.

Scripts used to name ``IMPROVED`` individually, so promoting a variant was a
seven-file edit — and a missed file does not fail loudly, it silently
calibrates or serves the previous encoder.
"""

from __future__ import annotations

import pytest

from arabic_legal_rag import config as C


def test_every_named_config_is_addressable():
    for name in ("baseline", "improved", "improved_gate",
                 "improved_contextual", "improved_score_only", "demo"):
        assert C.get_config(name).name == name


def test_unknown_config_fails_loudly():
    with pytest.raises(KeyError):
        C.get_config("improved_gatte")


def test_registry_names_match_their_keys():
    for name, cfg in C.CONFIGS.items():
        assert cfg.name == name


def test_demo_follows_the_shipped_encoder():
    """A demo on a different encoder would query the shipped index with the
    wrong model and return nonsense."""
    assert C.DEMO.embed_model == C.SHIPPED.embed_model
    assert C.DEMO.rerank_model == C.SHIPPED.rerank_model
    assert C.DEMO.chunk == C.SHIPPED.chunk


def test_demo_loads_the_same_index_as_shipped():
    assert C.DEMO.index_dir == C.SHIPPED.index_dir
    assert C.DEMO.chunks_path == C.SHIPPED.chunks_path


def test_demo_keeps_its_latency_trade():
    assert C.DEMO.retrieval.rerank_candidates == 15
    assert C.SHIPPED.retrieval.rerank_candidates == 30


def test_guardrail_provenance_tracks_both_models():
    prov = C.IMPROVED.guardrail_provenance
    assert C.IMPROVED.embed_model in prov
    assert C.IMPROVED.rerank_model in prov


def test_changing_the_encoder_invalidates_the_threshold():
    """Changing the encoder changes the candidate set the cross-encoder scores,
    so the old operating point no longer describes the same distribution."""
    assert C.IMPROVED_GATE.guardrail_is_calibrated() is False


def test_calibrated_for_is_a_recorded_fact_not_a_derived_default():
    """Regression: written as f"{EMBED_MODEL}|{RERANK_MODEL}", it followed
    whatever was configured and the staleness check always passed — so
    promoting a new reranker reported "calibrated" against a threshold cut on
    the old model's score distribution."""
    prov = C.GuardrailConfig().calibrated_for
    # Must name concrete models, and must not silently track the current ones.
    assert "|" in prov and "BAAI/bge-m3" in prov
    if C.RERANK_MODEL not in prov:
        assert C.IMPROVED.guardrail_is_calibrated() is False, (
            "threshold provenance does not match the shipped reranker, so the "
            "gate must report itself uncalibrated until 06_calibrate_gate reruns"
        )


def test_every_config_has_a_distinct_index_unless_it_shares_an_encoder():
    """Two configs may share an index only if chunking and encoder both match."""
    for a in C.CONFIGS.values():
        for b in C.CONFIGS.values():
            if a.index_dir == b.index_dir:
                assert a.chunk.slug() == b.chunk.slug()
                assert a.embed_model == b.embed_model
                assert a.chunk.contextual_header == b.chunk.contextual_header
