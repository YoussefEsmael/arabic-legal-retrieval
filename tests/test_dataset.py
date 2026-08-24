

# --- article identity across editions -------------------------------------

def test_mukarrar_is_a_distinct_provision_not_a_variant():
    """Article 126 and article 126 مكرر are different law; a key that collapses
    them would re-point gold at the wrong provision."""
    from arabic_legal_rag.evaluation.dataset import gold_article_key

    assert gold_article_key("126") != gold_article_key("126 مكررا")


def test_mukarrar_spelling_variants_match_across_editions():
    """doc_00001 writes `126 مكررا`, doc_00177 writes `126 مكرر` — same article.
    Keying on the literal string skipped the re-point entirely."""
    from arabic_legal_rag.evaluation.dataset import article_keys, gold_article_key

    assert gold_article_key("126 مكررا") in article_keys("مادة 126–مادة 126 مكرر")


def test_packed_label_yields_every_article_it_covers():
    from arabic_legal_rag.evaluation.dataset import article_keys, gold_article_key

    keys = article_keys("مادة 316–مادة 317")
    assert gold_article_key("316") in keys
    assert gold_article_key("317") in keys
    assert gold_article_key("318") not in keys


def test_article_key_handles_missing_and_malformed():
    from arabic_legal_rag.evaluation.dataset import article_keys, gold_article_key

    assert gold_article_key(None) is None
    assert gold_article_key("") is None
    assert gold_article_key("بدون رقم") is None
    assert article_keys("") == []
    assert article_keys(None) == []
