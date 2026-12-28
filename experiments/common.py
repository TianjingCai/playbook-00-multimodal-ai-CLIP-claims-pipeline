"""Shared helpers for the Try this experiments. They embed the five sample claims with CLIP in this
process and rank them with cosine similarity, the metric the Weaviate collection uses, so no Docker
is needed. With five claims, an exact ranking gives the same order Weaviate's index would.

prompts.py, xray_words.py and crowding.py import from this file. Running common.py itself does
nothing useful; it only loads the claims and defines helpers.
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np

# Hide Hugging Face / CLIP load chatter so the experiment tables stay readable.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent  # repository folder, one level above experiments/
sys.path.insert(0, str(ROOT))  # so "from claims ..." works when the script is run from experiments/
from claims import config, store  # noqa: E402
from claims.embeddings import embed_image, embed_text  # noqa: E402

# One dict per sample claim: claim_id, pet_name, breed, notes, xray_path, photo_path, policy fields.
# Loaded once at import. Same records store.ingest writes to Weaviate.
CLAIMS = store.load_claims()


def images(field: str) -> np.ndarray:
    """Embed one image per claim and stack the vectors as a table.

    field: claim dict key for the file path. Use "xray_path" or "photo_path".
    Returns shape (n_claims, 512). Row i is CLAIMS[i]'s L2-normalized CLIP image vector.
    config.ROOT / path turns the stored relative path into an absolute file path.
    """
    return np.array([embed_image(config.ROOT / c[field]) for c in CLAIMS])


def texts(values) -> np.ndarray:
    """Embed each string and stack the vectors as a table.

    values: a list of query sentences, one per claim, in the same order as CLAIMS.
    Returns shape (n_queries, 512). Row i is the L2-normalized CLIP text vector for values[i].
    """
    return np.array([embed_text(v) for v in values])


def rank_scores(similarity: np.ndarray):
    """Score a square similarity table where query i should match claim i.

    similarity[i, j]: cosine similarity of query i against claim j.
    Built as texts(queries) @ targets.T, or images @ images.T.
    The right answer for row i is column i, so the diagonal is the correct-claim score.

    Returns (top1, margin, spread):
      top1: fraction of queries whose highest score is the right claim.
            1.0 means 5 of 5; 0.4 means 2 of 5.
      margin: average of (right-claim score - best wrong-claim score).
            Positive: the right claim won, by that amount on average.
            Negative: a wrong claim scored higher on average.
            Near zero: the ranking is fragile; a small change can swap first place.
      spread: average of (highest score in the row - lowest score in the row).
            Ignores which claim is correct. Small spread means the five claims
            look almost equally similar to the query, so search can barely tell them apart.
    """
    n = len(similarity)
    # argmax(axis=1) is the winning column of each row. Compare with 0,1,2,3,4.
    top1 = float(np.mean(similarity.argmax(axis=1) == np.arange(n)))
    # np.delete(row, i) drops the correct column; .max() is the best remaining (wrong) score.
    margin = float(np.mean([similarity[i, i] - np.delete(similarity[i], i).max() for i in range(n)]))
    spread = float(np.mean(similarity.max(axis=1) - similarity.min(axis=1)))
    return top1, margin, spread
