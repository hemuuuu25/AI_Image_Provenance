"""
text_analysis.py

Two related similarity checks:

1. text_similarity(text_a, text_b): TF-IDF + cosine similarity between two
   pieces of article text. Used mainly to compare the CURRENT article's
   text against the text of an EARLIER article that used the same (or a
   near-duplicate) image, per provenance.py. A low similarity between the
   two contexts is the actual "possible contextual mismatch" signal --
   e.g. the same photo captioned for a 2019 wildfire showing up again in a
   different-continent flood story.

2. image_text_similarity(image_path, text): optional CLIP-based
   image/text similarity, checking whether the image plausibly relates to
   its OWN article's text at all. This requires open_clip_torch (listed as
   an optional dependency); if it isn't installed, this function returns
   None and evidence_fusion.py simply omits that signal rather than
   inventing a number.
"""

import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("text_analysis")

_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None
_clip_load_attempted = False


def text_similarity(text_a: str, text_b: str) -> float:
    """Cosine similarity in [0, 1] between two texts via TF-IDF. Returns
    None if either text is empty (nothing meaningful to compare)."""
    text_a = (text_a or "").strip()
    text_b = (text_b or "").strip()
    if not text_a or not text_b:
        return None
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([text_a, text_b])
        sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return float(sim)
    except ValueError:
        # e.g. both texts consist only of stop words
        return None


def _try_load_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer, _clip_load_attempted
    if _clip_load_attempted:
        return
    _clip_load_attempted = True
    try:
        import open_clip
        import torch

        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        model.eval()
        _clip_model, _clip_preprocess, _clip_tokenizer = model, preprocess, tokenizer
        logger.info("CLIP (ViT-B-32) loaded for image/text similarity.")
    except Exception as exc:
        logger.info("CLIP not available (%s) -- image/text similarity will be skipped, not faked.", exc)


def image_text_similarity(image_path: str, text: str):
    """Cosine similarity between a CLIP image embedding and a CLIP text
    embedding, in [-1, 1]. Returns None if open_clip/torch is not
    installed or text is empty -- caller must treat None as "unavailable,"
    never as zero."""
    text = (text or "").strip()
    if not text:
        return None

    _try_load_clip()
    if _clip_model is None:
        return None

    import torch
    from PIL import Image

    try:
        image = _clip_preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0)
        tokens = _clip_tokenizer([text[:300]])
        with torch.no_grad():
            image_features = _clip_model.encode_image(image)
            text_features = _clip_model.encode_text(tokens)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            sim = (image_features @ text_features.T).item()
        return float(sim)
    except Exception as exc:
        logger.warning("CLIP similarity failed for %s: %s", image_path, exc)
        return None
