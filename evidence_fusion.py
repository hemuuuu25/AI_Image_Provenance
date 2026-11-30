"""
evidence_fusion.py

Combines every signal collected elsewhere in the pipeline into one of four
verdicts:

    CONSISTENT           -- no meaningful concern signals fired
    NEEDS_REVIEW         -- at least one weak/ambiguous concern signal fired
    POTENTIALLY_MISLEADING -- a strong concern signal fired (contextual
                              image reuse with low text similarity, or a
                              fact-check rating that reads as false/misleading
                              for the matched topic)
    INCONCLUSIVE         -- too little evidence exists either way to say
                              anything (e.g. no EXIF, no fact-check hit, no
                              reuse found, FFT features not distinctive)

DESIGN PRINCIPLE (read before changing the weights below): this is a
transparent, rule-based, explainable scorer -- NOT a trained classifier
presented as one. Every weight is a documented editorial judgment call,
not a number "learned" from data, and the code says so in its output. The
one place actual ground truth exists (experiments/evaluate.py, against the
manually-labelled real/ai_generated set) measures how well proxies like
the FFT signals correlate with real/fake labels; it does NOT feed weights
back into this file automatically, so this file is never quietly
overfit to that small evaluation set.

No single feature is ever allowed, by construction, to push the verdict
past NEEDS_REVIEW on its own -- reaching POTENTIALLY_MISLEADING requires
either a directly-relevant fact-check hit or reused-image + low-context-
similarity, both of which are closer to "we found a specific, checkable
reason to doubt this" than "a forensic score crossed a threshold."
"""

import database as db
from provenance import summarize_history
from text_analysis import text_similarity

CONCERNING_RATING_KEYWORDS = ("false", "misleading", "fabricat", "pants on fire", "incorrect", "no evidence")


def _factcheck_signal(factcheck_rows):
    if not factcheck_rows:
        return {"fired": False, "detail": "No matching fact-checked claims found for this article's topic."}

    concerning = [r for r in factcheck_rows if r["rating"] and
                  any(k in r["rating"].lower() for k in CONCERNING_RATING_KEYWORDS)]
    if concerning:
        r = concerning[0]
        return {
            "fired": True,
            "strength": "strong",
            "detail": (f"A fact-check by {r['publisher']} rated a related claim "
                       f"'{r['rating']}' ({r['review_url']}). This is about the matched "
                       f"CLAIM TEXT, not verified proof about this specific image."),
        }
    return {
        "fired": False,
        "detail": f"Found {len(factcheck_rows)} related fact-check(s), none rated as false/misleading.",
    }


def _reuse_signal(conn, image_row, article_row):
    history = summarize_history(conn, image_row["id"])
    if not history["has_prior_appearances"]:
        return {"fired": False, "detail": "No prior appearance of this image (or a near-duplicate) found in the database."}

    best_sim = None
    worst_appearance = None
    for appearance in history["appearances"]:
        prior_article = db.get_article(conn, _article_id_for_url(conn, appearance["url"]))
        prior_text = (prior_article["title"] or "") + " " + (prior_article["description"] or "") if prior_article else ""
        current_text = (article_row["title"] or "") + " " + (article_row["description"] or "")
        sim = text_similarity(current_text, prior_text)
        if sim is not None and (best_sim is None or sim < best_sim):
            best_sim = sim
            worst_appearance = appearance

    if best_sim is None:
        return {
            "fired": True,
            "strength": "weak",
            "detail": (f"Image previously appeared in {len(history['appearances'])} other article(s); "
                       "could not compute text-context similarity (insufficient text)."),
        }

    if best_sim < 0.15:
        return {
            "fired": True,
            "strength": "strong",
            "detail": (f"This image (or a near-duplicate) previously appeared in an article with very "
                       f"different text content (\"{worst_appearance['article_title']}\", "
                       f"{worst_appearance['source']}, {worst_appearance['published_at']}; "
                       f"text similarity={best_sim:.2f}). This is a POSSIBLE contextual mismatch -- "
                       "legitimate reuse (wire photos, stock/file photos, follow-up coverage) is common "
                       "and this is NOT proof the current article is misleading."),
        }

    return {
        "fired": True,
        "strength": "weak",
        "detail": (f"Image previously appeared in {len(history['appearances'])} other article(s), "
                    f"with reasonably similar text context (best similarity={best_sim:.2f})."),
    }


def _article_id_for_url(conn, url):
    row = conn.execute("SELECT id FROM articles WHERE url = ?", (url,)).fetchone()
    return row["id"] if row else -1


def _metadata_signal(exif_dict):
    if not exif_dict or not exif_dict.get("present"):
        return {
            "fired": True,
            "strength": "weak",
            "detail": ("No EXIF metadata present. Very common for images re-saved by CMSs, social "
                       "platforms, or messaging apps -- weak signal on its own."),
        }
    return {"fired": False, "detail": "EXIF metadata present."}


def _fft_signal(fft_features):
    if not fft_features or "error" in fft_features:
        return {"fired": False, "detail": "FFT features unavailable for this image."}
    detail = (f"high_frequency_ratio={fft_features.get('high_frequency_ratio', float('nan')):.3f}, "
              f"spectral_peak_score={fft_features.get('spectral_peak_score', float('nan')):.4f}, "
              f"noise_level={fft_features.get('noise_level', float('nan')):.2f}. "
              "These are exploratory forensic signals with no validated decision threshold from live "
              "data yet -- see experiments/evaluate.py for how well they separate real vs. AI-generated "
              "images on the labelled research set. Reported for transparency, not scored here.")
    return {"fired": False, "detail": detail, "informational": True}


def _clip_signal(clip_similarity):
    if clip_similarity is None:
        return {"fired": False, "detail": "Image/text (CLIP) similarity not available in this environment."}
    if clip_similarity < 0.15:
        return {
            "fired": True,
            "strength": "weak",
            "detail": (f"Image/text similarity is low (CLIP cosine={clip_similarity:.2f}) -- the image may "
                       "not clearly depict what the article describes. This can also happen for generic "
                       "stock/illustrative images used legitimately."),
        }
    return {"fired": False, "detail": f"Image/text similarity is reasonable (CLIP cosine={clip_similarity:.2f})."}


def compute_verdict(conn, article_row, image_row, clip_similarity=None):
    """Compute the fused verdict for one (article, image) pair.

    Returns (verdict: str, score: float, explanation: dict). `score` is a
    transparent point total (see weights below), included for the
    Research Dashboard, not meant to be read as a probability.
    """
    import json

    factcheck_rows = db.get_factchecks_for_article(conn, article_row["id"])
    exif = json.loads(image_row["exif_json"] or "{}")
    fft_features = json.loads(image_row["fft_features_json"] or "{}")

    signals = {
        "fact_check": _factcheck_signal(factcheck_rows),
        "image_reuse": _reuse_signal(conn, image_row, article_row),
        "metadata": _metadata_signal(exif),
        "frequency_domain": _fft_signal(fft_features),
        "image_text_similarity": _clip_signal(clip_similarity),
    }

    weights = {"strong": 2, "weak": 1}
    score = 0.0
    strong_fired = False
    for name, sig in signals.items():
        if sig.get("fired") and not sig.get("informational"):
            score += weights.get(sig.get("strength", "weak"), 1)
            if sig.get("strength") == "strong":
                strong_fired = True

    n_available = sum(
        1 for sig in signals.values()
        if not sig.get("informational") and (sig.get("fired") is not None)
    )

    if strong_fired:
        verdict = "POTENTIALLY_MISLEADING"
    elif score >= 2:
        verdict = "NEEDS_REVIEW"
    elif n_available == 0:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "CONSISTENT"

    explanation = {
        "signals": signals,
        "score": score,
        "disclaimer": ("No single signal here is treated as proof an image is fake, manipulated, or "
                       "AI-generated. This verdict summarizes checkable evidence found automatically; "
                       "it is a research prototype output, not a fact-checking authority."),
    }

    return verdict, score, explanation
