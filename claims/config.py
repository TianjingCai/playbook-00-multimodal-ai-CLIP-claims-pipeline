"""Paths and connection settings (environment variables override the defaults).

No functions live here. store, search, embeddings, and evaluate all import these names.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository folder; used to resolve stored image paths
DATA = ROOT / "data"                           # sample claim files
CLAIM_NOTES = DATA / "ClaimNotes"              # CLM001_description.txt, one note per claim
VET_NOTES = DATA / "VetNotes"                  # CLM001_vet_notes.txt, held out for evaluation
XRAYS = DATA / "PetXrays"                      # filenames start with the pet name, e.g. emma_...
PHOTOS = DATA / "PetPhotos"                    # same pet-name prefix rule as the X-rays
POLICIES = DATA / "StructuredData" / "policy_details.csv"  # one row per claim: pet, breed, coverage
HISTORY = DATA / "StructuredData" / "claim_history.csv"    # treatment rows joined by claim_id

WEAVIATE_HOST = os.environ.get("WEAVIATE_HOST", "localhost")  # Weaviate container host
WEAVIATE_PORT = int(os.environ.get("WEAVIATE_PORT", "8080"))  # REST port
WEAVIATE_GRPC_PORT = int(os.environ.get("WEAVIATE_GRPC_PORT", "50051"))  # v4 Python client uses gRPC
COLLECTION = "ClaimDocument"  # one Weaviate object per claim
CLIP_MODEL = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch32")  # Hugging Face CLIP id
# If set, embed_text / embed_image call this API (python app.py) instead of loading CLIP here.
EMBEDDING_API_URL = os.environ.get("EMBEDDING_API_URL", "")
