"""Arabic Legal RAG Agent — retrieval over Egyptian legal texts.

Package layout:
    config      frozen experiment configuration (serialised into every result)
    arabic      Arabic normalisation / tokenisation used by the lexical arm
    ingest      corpus loading + data-quality reporting
    chunking    fixed-token baseline vs article-boundary chunkers
    indexing    dense (FAISS) + sparse (BM25) index construction
    retrieval   hybrid fusion, reranking, the Retriever facade
    evaluation  eval set, retrieval metrics, LLM-as-judge faithfulness
    agent       routing, confidence gate, grounded generation
"""

__version__ = "0.1.0"
