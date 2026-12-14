"""The retrieval core of GovRAG: the RAG subgraph's schemas, its three steps, the selection rule and
the exact search in PostgreSQL with pgvector (D4-11 to D4-17; RAG-01, RAG-02, DATA-03).

The subgraph takes a query and an optional context, and returns ranked passages with their source
and chunk ids, or an explicit "nothing relevant". It knows nothing of plans or tools and writes no
answer. Its embedder and its store come from outside, so each step is tested alone, with designed
vectors and no model. The graph itself is built in ``graph.py`` (plan 04-08), the one module of
this package that uses LangGraph.
"""
