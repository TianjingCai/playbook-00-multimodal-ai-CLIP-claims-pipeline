"""Multimodal pet-insurance claim search: CLIP embeddings in Weaviate.

This file marks claims/ as a package so other modules can import claims.store,
claims.search, and claims.embeddings. Importing claims does not load CLIP,
connect to Weaviate, or read any claim files.
"""
