"""Try this 2: can words find an X-ray? (make try-xray-words)

CLIP was trained on photos and their captions from the web, not on radiographs. Each sample claim
says which part of the body was X-rayed. This searches the five X-rays with a sentence naming that
body part, and does the same for the photos with the breed, for comparison. No Docker needed.

Change the sentences in BODY_PARTS and run it again.
"""

import sys

import numpy as np

from common import CLAIMS, images, rank_scores, texts

# Query sentence for each claim, taken from ClaimNotes/ and VetNotes/.
# The right X-ray for "an X-ray of a dog's hip" is CLM001 Emma.
# CLIP usually cannot read hip vs shoulder vs chest on a radiograph, so this search is weak.
BODY_PARTS = {
    "CLM001": "an X-ray of a dog's hip",
    "CLM002": "an X-ray of a dog's shoulder",
    "CLM003": "an X-ray of a dog's hind legs",
    "CLM004": "a chest X-ray of a dog",
    "CLM005": "an X-ray of a dog's lower spine",
}


def main() -> int:
    """Compare body-part -> X-ray with breed -> photo, then print each X-ray query's winner."""
    xrays = images("xray_path")    # (5, 512) original X-ray vectors
    photos = images("photo_path")  # (5, 512) original pet-photo vectors
    # Each row: printed label, five query sentences, five target image vectors.
    rows = [
        ("body part -> X-ray", [BODY_PARTS[c["claim_id"]] for c in CLAIMS], xrays),
        ("breed -> pet photo", [f"a photo of a {c['breed']}" for c in CLAIMS], photos),
    ]
    print(f"{'search':<20}  {'right claim first':>17}  {'margin':>7}  {'spread':>6}")
    for name, queries, targets in rows:
        # texts(queries) @ targets.T is (5, 5): query i vs image j. Diagonal is the right claim.
        top1, margin, spread = rank_scores(texts(queries) @ targets.T)
        print(f"{name:<20}  {top1 * 5:>11.0f} of 5  {margin:>+7.3f}  {spread:>6.3f}")
    print("\nWhat each sentence found first among the X-rays:")
    # Same X-ray search again, this time printing the winning pet for each sentence.
    similarity = texts([BODY_PARTS[c["claim_id"]] for c in CLAIMS]) @ xrays.T
    for c, row in zip(CLAIMS, similarity):
        best = CLAIMS[int(np.argmax(row))]  # claim whose X-ray scored highest for this sentence
        # row.min() to row.max() is this query's spread. X-ray rows are typically ~0.02 wide.
        print(f"  {BODY_PARTS[c['claim_id']]:<31} -> {best['pet_name']:<5} (expected {c['pet_name']}; "
              f"similarities {row.min():.3f} to {row.max():.3f})")
    print("\nSpread: the highest similarity in a row minus the lowest, averaged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
