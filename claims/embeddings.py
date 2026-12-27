"""
CLIP embeddings for text and images, L2-normalized so that cosine distance compares them fairly.

CLIP maps text and images into one 512-dimensional space: a sentence and a photo it describes land
close together. That is what lets a text query find a pet photo. CLIP was trained on web images, not
radiographs; on X-rays it measures visual similarity, not medical findings.

CLIP itself returns a direction, not always a unit vector. Hugging Face get_*_features leaves
normalization to the caller, so _vector() divides by the L2 length. After that, cosine similarity
is just the dot product, and a text vector can be compared with an image vector.
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Union

import numpy as np
import requests
from PIL import Image

from claims import config


@lru_cache(maxsize=1)
def _model():
    """Load CLIP and its processor once. Later calls reuse the cached pair.

    CLIP_MODEL defaults to openai/clip-vit-base-patch32 (~600 MB on first download).
    Gradients are off and eval() is set because this process only embeds, it does not train.
    The processor turns a string or image into the tensors the model expects.
    """
    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_grad_enabled(False)
    model = CLIPModel.from_pretrained(config.CLIP_MODEL).eval()
    return model, CLIPProcessor.from_pretrained(config.CLIP_MODEL)


def _vector(features) -> np.ndarray:
    """Turn CLIP's raw output into a length-1 float32 vector of 512 numbers.

    features: return value of get_text_features or get_image_features.
    pooler_output: the single summary vector for the whole input. Transformers 5 returns
    an output object; the projected CLIP embedding is stored on pooler_output. Older
    versions returned the tensor itself, so getattr falls back to features.
    detach: drop training bookkeeping. cpu: NumPy needs CPU memory. numpy()[0]: drop the
    batch dimension (this code always embeds one item). astype float32: usual embedding dtype.
    Divide by np.linalg.norm: L2-normalize so cosine comparison ignores vector length.
    """
    tensor = getattr(features, "pooler_output", features)
    v = tensor.detach().cpu().numpy()[0].astype(np.float32)
    return v / np.linalg.norm(v)


def embed_text(text: str) -> List[float]:
    """Embed one string. Returns 512 floats. Used for claim notes and text queries.

    text: the sentence or claim note.
    If EMBEDDING_API_URL is set, POST to that API instead of loading CLIP here.
    processor text=[text]: CLIP expects a batch; this is a batch of one.
    return_tensors="pt": PyTorch tensors.
    padding=True: pad to CLIP's fixed text length.
    truncation=True: cut text longer than CLIP's 77 tokens.
    ** unpacks the processor dict into get_text_features(input_ids=..., attention_mask=...).
    get_text_features: CLIP text encoder; returns the embedding, not generated text.
    """
    if config.EMBEDDING_API_URL:
        return _remote({"text": text})
    model, processor = _model()
    return _vector(model.get_text_features(**processor(text=[text], return_tensors="pt", padding=True,
                                                         truncation=True))).tolist()


def embed_image(image: Union[str, Path, Image.Image]) -> List[float]:
    """Embed one image. Returns 512 floats. Used for both X-rays and pet photos.

    image: a file path or an already opened PIL image.
    The category (xray vs photo) is chosen later, when the vector is stored or searched.
    convert("RGB"): CLIP expects 3-channel images.
    Same API fallback as embed_text, but only when the input is a path, not a PIL image.
    """
    if config.EMBEDDING_API_URL and not isinstance(image, Image.Image):
        return _remote({}, image)
    picture = image if isinstance(image, Image.Image) else Image.open(image)
    model, processor = _model()
    return _vector(model.get_image_features(**processor(images=picture.convert("RGB"), return_tensors="pt"))).tolist()


def _remote(form: dict, image_path=None) -> List[float]:
    """Ask the embedding API for a vector. Unused in the default playbook run.

    form: {"text": "..."} for a text embedding.
    image_path: if set, upload that file and read image_embedding from the JSON reply.
    timeout=120: CLIP on the server can be slow on the first request.
    """
    files = {"image": open(image_path, "rb")} if image_path else None
    try:
        response = requests.post(f"{config.EMBEDDING_API_URL.rstrip('/')}/embed", data=form, files=files, timeout=120)
    finally:
        if files:
            files["image"].close()
    response.raise_for_status()
    body = response.json()
    return body["image_embedding"] if image_path else body["text_embedding"]
