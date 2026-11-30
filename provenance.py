"""
provenance.py

Compares a newly-collected image against every image already in the
database and reports:
  - exact duplicates (identical SHA-256)
  - near-duplicates (small Hamming distance between perceptual hashes --
    catches re-crops, re-compression, resizing, minor edits, watermark
    overlays, etc.)

This module deliberately does NOT decide whether a reused image means the
news is fake. A photo legitimately gets reused (wire-service syndication,
stock photography, a publication illustrating a story with an older,
clearly-captioned file photo). What this module hands back is a fact:
"this image (or a visually near-identical one) was already seen in
article X, published at time T, from source S." evidence_fusion.py is the
only place that turns that fact into part of a verdict, and even there it
is phrased as "possible contextual mismatch," never "fake."
"""

import database as db
from image_analysis import hamming_distance

NEAR_DUPLICATE_HAMMING_THRESHOLD = 10  # standard threshold for a 64-bit perceptual hash


def find_and_record_matches(conn, new_image_row) -> list:
    """Compare new_image_row against every other image in the DB, record matches, return them."""
    matches_found = []
    candidates = db.list_all_images(conn, exclude_id=new_image_row["id"])

    for other in candidates:
        match_type, distance = _compare(new_image_row, other)
        if match_type:
            db.insert_image_match(conn, new_image_row["id"], other["id"], match_type, distance)
            matches_found.append({"matched_image_id": other["id"], "match_type": match_type, "distance": distance})

    return matches_found


def _compare(img_a, img_b):
    if img_a["sha256"] and img_b["sha256"] and img_a["sha256"] == img_b["sha256"]:
        return "exact_sha256", 0

    best_distance = None
    if img_a["phash"] and img_b["phash"]:
        best_distance = hamming_distance(img_a["phash"], img_b["phash"])
    if img_a["dhash"] and img_b["dhash"]:
        d2 = hamming_distance(img_a["dhash"], img_b["dhash"])
        best_distance = d2 if best_distance is None else min(best_distance, d2)

    if best_distance is not None and best_distance <= NEAR_DUPLICATE_HAMMING_THRESHOLD:
        return "near_duplicate_phash", best_distance

    return None, None


def summarize_history(conn, image_id) -> dict:
    """Human-readable summary of where this image (or a near-duplicate) was seen before."""
    matches = db.get_matches_for_image(conn, image_id)
    if not matches:
        return {"has_prior_appearances": False, "appearances": []}

    appearances = [{
        "article_title": m["matched_title"],
        "source": m["matched_source"],
        "published_at": m["matched_published_at"],
        "url": m["matched_url"],
        "match_type": m["match_type"],
        "hash_distance": m["hash_distance"],
    } for m in matches]

    return {"has_prior_appearances": True, "appearances": appearances}
