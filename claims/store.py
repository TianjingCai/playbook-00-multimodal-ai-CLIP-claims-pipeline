"""
The claims collection in Weaviate, and loading the sample claims into it.

Each claim is one object with its policy, history and notes as properties, and three named vectors:
  text   the claim description (CLIP text embedding)
  xray   the claim's X-ray (CLIP image embedding)
  photo  the pet's photo (CLIP image embedding)
Searching by X-ray compares X-rays with X-rays; searching by photo, photos with photos; a text query
can search the claim descriptions, or the photos (CLIP puts text and images in one space).

The claim fields and the three vectors are associated by writing them onto the same object.
Weaviate keeps one HNSW graph per named vector. Each graph node holds only that one vector;
after search finds the nearest nodes, the full claim object is returned.

The index lives in Weaviate (Docker volume weaviate-data), not in data/ or the Python files.
ingest() upserts by a UUID derived from claim_id, and re-embeds a vector only when its input
hash or CLIP_MODEL changed.
"""
import hashlib
import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import weaviate
from weaviate.classes.config import Configure, DataType, Property, VectorDistances

from claims import config
from claims.embeddings import embed_image, embed_text

VECTORS = ("text", "xray", "photo")  # named vector slots; each gets its own HNSW cosine index
UPSERT_PROPERTIES = ("clip_model", "text_hash", "xray_hash", "photo_hash")  # needed to skip re-embed


def connect() -> weaviate.WeaviateClient:
    """Open a client to local Weaviate. Caller must close it."""
    return weaviate.connect_to_local(host=config.WEAVIATE_HOST, port=config.WEAVIATE_PORT,
                                     grpc_port=config.WEAVIATE_GRPC_PORT)


def create_collection(client: weaviate.WeaviateClient, replace: bool = True):
    """Create the empty ClaimDocument collection: field names, types, and three vector slots.

    client: open Weaviate connection.
    replace: True deletes an existing collection and starts over. False reuses it.
    skip_vectorization on path/hash fields: this pipeline supplies CLIP vectors itself.
    self_provided: Python sends the vectors; Weaviate does not embed the text.
    hnsw: neighbor graph for fast nearest-vector search.
    COSINE: rank by direction. Matches the L2-normalized CLIP vectors.
    """
    if client.collections.exists(config.COLLECTION):
        if not replace:
            return client.collections.get(config.COLLECTION)
        client.collections.delete(config.COLLECTION)
    text = DataType.TEXT
    return client.collections.create(
        config.COLLECTION,
        description="Pet-insurance claim: notes, X-ray, pet photo, policy and history",
        properties=[
            Property(name="claim_id", data_type=text),
            Property(name="pet_name", data_type=text),
            Property(name="breed", data_type=text),
            Property(name="clinic", data_type=text),
            Property(name="policy_id", data_type=text),
            Property(name="claim_note", data_type=text),
            Property(name="vet_note", data_type=text),
            Property(name="xray_path", data_type=text, skip_vectorization=True),
            Property(name="photo_path", data_type=text, skip_vectorization=True),
            Property(name="deductible", data_type=DataType.NUMBER),
            Property(name="co_pay_percent", data_type=DataType.NUMBER),
            Property(name="xray_covered", data_type=DataType.BOOL),
            Property(name="surgery_covered", data_type=DataType.BOOL),
            Property(name="dental_covered", data_type=DataType.BOOL),
            Property(name="claim_history", data_type=text),  # JSON string; Weaviate field is TEXT
            Property(name="total_claimed", data_type=DataType.NUMBER),
            Property(name="clip_model", data_type=text),  # which CLIP model made the stored vectors
            Property(name="text_hash", data_type=text, skip_vectorization=True),
            Property(name="xray_hash", data_type=text, skip_vectorization=True),
            Property(name="photo_hash", data_type=text, skip_vectorization=True),
        ],
        vector_config=[Configure.Vectors.self_provided(
            name=name, vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE))
            for name in VECTORS],
    )


def _file_for(folder: Path, pet: str) -> Optional[Path]:
    """Find one image whose filename starts with '<pet>_', case-insensitive. First sorted match."""
    matches = sorted(p for p in folder.iterdir() if p.name.lower().startswith(pet.lower() + "_"))
    return matches[0] if matches else None


def _stored_path(path: Path) -> str:
    """Relative to the repository when the file is inside it (the sample), else absolute (your own data)."""
    try:
        return str(path.resolve().relative_to(config.ROOT))
    except ValueError:
        return str(path.resolve())


def load_claims() -> List[Dict]:
    """Read the sample files into one dict per claim. Does not call Weaviate or CLIP.

    Input is files, not JSON: policy CSV, history CSV, note text files, and image paths.
    Dict keys match the collection properties. Images are stored as paths only; CLIP
    reads the files later. claim_history is packed as JSON text because that field is TEXT.
    """
    policies = pd.read_csv(config.POLICIES)
    history = pd.read_csv(config.HISTORY)
    claims = []
    for row in policies.to_dict("records"):
        claim_id, pet = row["claim_id"], row["pet_name"]
        events = history[history["claim_id"] == claim_id]
        claims.append({
            "claim_id": claim_id, "pet_name": pet, "breed": row["breed"], "clinic": row["clinic"],
            "policy_id": row["policy_id"],
            "claim_note": (config.CLAIM_NOTES / f"{claim_id}_description.txt").read_text().strip(),
            "vet_note": (config.VET_NOTES / f"{claim_id}_vet_notes.txt").read_text().strip(),
            "xray_path": _stored_path(_file_for(config.XRAYS, pet)),
            "photo_path": _stored_path(_file_for(config.PHOTOS, pet)),
            "deductible": float(row["deductible"]), "co_pay_percent": float(row["co_pay_percent"]),
            "xray_covered": bool(row["xray_covered"]), "surgery_covered": bool(row["surgery_covered"]),
            "dental_covered": bool(row["dental_covered"]),
            "claim_history": events[["date", "type", "amount"]].to_json(orient="records"),
            "total_claimed": float(events["amount"].sum()),
        })
    return claims


def _sha256_text(value: str) -> str:
    """Hash a claim note so ingest can tell whether the text changed."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    """Hash image bytes, not just the path, so an in-place file replace is detected."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def claim_uuid(claim_id: str):
    """Stable Weaviate id for a claim. CLM001 always maps to the same UUID."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"claims/{claim_id}")


def _collection_for_upsert(client: weaviate.WeaviateClient):
    """Keep the existing collection when it already has the upsert fields; otherwise create it."""
    if client.collections.exists(config.COLLECTION):
        collection = client.collections.get(config.COLLECTION)
        names = {prop.name for prop in collection.config.get().properties}
        if set(UPSERT_PROPERTIES) <= names:
            return collection
        client.collections.delete(config.COLLECTION)  # old schema without hashes: rebuild once
    return create_collection(client, replace=False)


def _named_vectors(obj) -> Dict:
    """Named vectors come back as {"text": ..., "xray": ..., "photo": ...}."""
    vectors = getattr(obj, "vector", None) or {}
    return vectors if isinstance(vectors, dict) else {}


def _vectors_for(collection, claim: Dict, uid) -> Dict:
    """Reuse a stored vector when its input hash and CLIP model are unchanged; otherwise re-embed.

    collection: ClaimDocument handle.
    claim: dict from load_claims(); this function also writes clip_model and the three hashes onto it.
    uid: claim_uuid(claim_id).
    If CLIP_MODEL changed, all three vectors are recomputed. Mixing models in one index is invalid.
    """
    text_hash = _sha256_text(claim["claim_note"])
    xray_hash = _sha256_file(config.ROOT / claim["xray_path"])
    photo_hash = _sha256_file(config.ROOT / claim["photo_path"])
    claim["clip_model"] = config.CLIP_MODEL
    claim["text_hash"] = text_hash
    claim["xray_hash"] = xray_hash
    claim["photo_hash"] = photo_hash

    existing = collection.query.fetch_object_by_id(uid, include_vector=True)
    reuse = existing is not None and existing.properties.get("clip_model") == config.CLIP_MODEL
    old = existing.properties if existing else {}
    old_vectors = _named_vectors(existing) if existing else {}

    return {
        "text": old_vectors["text"] if reuse and old.get("text_hash") == text_hash and "text" in old_vectors
                else embed_text(claim["claim_note"]),
        "xray": old_vectors["xray"] if reuse and old.get("xray_hash") == xray_hash and "xray" in old_vectors
                else embed_image(config.ROOT / claim["xray_path"]),
        "photo": old_vectors["photo"] if reuse and old.get("photo_hash") == photo_hash and "photo" in old_vectors
                 else embed_image(config.ROOT / claim["photo_path"]),
    }


def ingest(client: weaviate.WeaviateClient, verbose: bool = True) -> int:
    """Insert or replace each claim by UUID, then drop claims that are no longer in the source.

    client: open Weaviate connection.
    verbose: print one line per claim.
    properties=claim: the dict keys fill the collection fields.
    vector=vectors: the three named CLIP embeddings on the same object.
    uuid: stable id from claim_id, so a reload updates the same object.
    Weaviate adds or moves the HNSW nodes for text, xray, and photo when the object is written.
    """
    collection = _collection_for_upsert(client)
    claims = load_claims()
    keep = set()
    for claim in claims:
        uid = claim_uuid(claim["claim_id"])
        keep.add(str(uid))
        vectors = _vectors_for(collection, claim, uid)
        if collection.data.exists(uid):
            collection.data.replace(uuid=uid, properties=claim, vector=vectors)
        else:
            collection.data.insert(properties=claim, vector=vectors, uuid=uid)
        if verbose:
            print(f"  {claim['claim_id']} {claim['pet_name']:<6} ({claim['breed']}): note, X-ray and photo embedded")
    for obj in collection.iterator():
        if str(obj.uuid) not in keep:
            collection.data.delete_by_id(obj.uuid)
    return len(collection)


def history(claim: Dict) -> List[Dict]:
    """Parse the stored claim_history JSON string back into a list of treatment rows."""
    return json.loads(claim.get("claim_history") or "[]")
