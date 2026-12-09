"""Search-term expansion: find every way the literature names each concept of the protocol.

Pipeline (see `expand.py`): lexical variants -> thesaurus -> vocabulary mined from relevant
papers the current query misses -> optional local-model proposals -> live validation of each
candidate (new hits, topicality, known-paper recall) -> accept / reject with a logged reason ->
new protocol version. Every candidate keeps its origin and evidence for the PRISMA-S appendix.
"""
