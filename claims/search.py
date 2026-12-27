"""
Search the claims: by text, by X-ray, by pet photo, or by describing the pet in words.

    by_text("limping after a fall")          claim descriptions most like the text
    by_xray("data/PetXrays/...png")         claims whose X-ray looks most like this one
    by_photo("photo.jpg")                    claims whose pet photo looks most like this one
    by_description("a curly-haired dog")     pet photos that match the words (text -> image)

Search ranks by one named vector only: text, xray, or photo. After Weaviate finds the closest
claims, it returns the rest of each object (pet, notes, policy, history) because those fields
were stored on the same object at ingest time. Weaviate does not guess the vector type; the
caller names it as target_vector.
"""
from pathlib import Path
from typing import Dict, List, Union

from PIL import Image
from weaviate.classes.query import MetadataQuery

from claims import config
from claims.embeddings import embed_image, embed_text


def _near(client, vector: List[float], target: str, limit: int) -> List[Dict]:
    """Nearest-neighbor search on one named vector.

    client: open Weaviate connection.
    vector: 512-d CLIP query embedding (already normalized).
    target: which stored vector to compare against: "text", "xray", or "photo".
    limit: how many claims to return.

    near_vector: the query embedding.
    target_vector: selects which of the three HNSW graphs to walk. Each graph's nodes
    hold only that one named vector; the claim fields come back with the hit.
    return_metadata distance=True: include cosine distance (0 = identical direction).
    similarity = 1 - distance, so 1.000 means the query matched the stored vector itself.
    """
    collection = client.collections.get(config.COLLECTION)
    response = collection.query.near_vector(near_vector=vector, target_vector=target, limit=limit,
                                            return_metadata=MetadataQuery(distance=True))
    return [{**o.properties, "similarity": round(1 - o.metadata.distance, 4), "matched_on": target}
            for o in response.objects]


def by_text(client, text: str, limit: int = 5) -> List[Dict]:
    """Search claim-note vectors with a text query. target_vector="text"."""
    return _near(client, embed_text(text), "text", limit)


def by_description(client, text: str, limit: int = 5) -> List[Dict]:
    """Search pet-photo vectors with words. CLIP puts the sentence and photo in one space.

    Example: "a curly-haired dog" can find Emma's Goldendoodle photo. Breed words work;
    a pet's name does not, because the photo does not show the name.
    """
    return _near(client, embed_text(text), "photo", limit)


def by_xray(client, image: Union[str, Path, Image.Image], limit: int = 5) -> List[Dict]:
    """Search X-ray vectors with an X-ray image. Image-to-image, not words-to-X-ray."""
    return _near(client, embed_image(image), "xray", limit)


def by_photo(client, image: Union[str, Path, Image.Image], limit: int = 5) -> List[Dict]:
    """Search pet-photo vectors with a pet photo."""
    return _near(client, embed_image(image), "photo", limit)


def keyword(client, text: str, limit: int = 5, fields=("claim_note", "vet_note")) -> List[Dict]:
    """BM25 keyword search over the notes, for comparison with the embedding search.

    Does not use CLIP. Scores claims by word overlap, with rarer words counting more.
    text: query words, e.g. "cough".
    fields: which text properties to search. evaluate.py uses claim_note only, so the
    stored vet notes are not the answer key.
    score: BM25 score, higher is a better keyword match.
    matched_on="keywords": marks this hit as keyword search, not vector search.
    """
    collection = client.collections.get(config.COLLECTION)
    response = collection.query.bm25(query=text, query_properties=list(fields), limit=limit,
                                     return_metadata=MetadataQuery(score=True))
    return [{**o.properties, "score": round(o.metadata.score, 4), "matched_on": "keywords"} for o in response.objects]


def describe(result: Dict) -> str:
    """Format one search hit for the command-line printer.

    Uses similarity for vector hits and score for BM25 hits. Also prints policy coverage,
    deductible, co-pay, total claimed, and the claim note.
    """
    covered = [k.replace("_covered", "") for k in ("xray_covered", "surgery_covered", "dental_covered") if result.get(k)]
    score = f"similarity {result['similarity']:.3f}" if "similarity" in result else f"BM25 {result['score']:.2f}"
    return (f"{result['claim_id']} {result['pet_name']} ({result['breed']}, {result['clinic']}): {score}\n"
            f"    policy {result['policy_id']}: covers {', '.join(covered) or 'none of x-ray/surgery/dental'}; "
            f"deductible ${result['deductible']:.0f}, co-pay {result['co_pay_percent']:.0f}%; "
            f"claimed so far ${result['total_claimed']:.0f}\n"
            f"    \"{result['claim_note']}\"")
