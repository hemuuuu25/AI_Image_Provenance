"""
evidence_quality.py

Evidence-aware confidence calculation.

Important principle:

Missing evidence is NEUTRAL.
It must not automatically increase or decrease the verdict.

The module calculates:
    - evidence coverage
    - positive evidence
    - negative evidence
    - contradiction
    - confidence
    - uncertainty
"""

from typing import Dict, Any


DEFAULT_WEIGHTS = {
    "forensics": 0.25,
    "provenance": 0.20,
    "text_consistency": 0.20,
    "factcheck": 0.20,
    "source_context": 0.15,
}


def clamp(value, low=0.0, high=1.0):
    return max(
        low,
        min(high, float(value)),
    )


def calculate_evidence_quality(
    signals: Dict[str, Any],
    weights=None,
) -> Dict[str, Any]:
    """
    signals format:

    {
        "forensics": {
            "available": True,
            "score": 0.7
        },
        "provenance": {
            "available": False
        },
        ...
    }

    score:
        0 = evidence points toward misleading
        0.5 = neutral
        1 = evidence supports consistency
    """

    weights = (
        weights or
        DEFAULT_WEIGHTS
    )

    weighted_sum = 0.0
    available_weight = 0.0

    positive_weight = 0.0
    negative_weight = 0.0

    details = {}

    for name, weight in weights.items():

        signal = signals.get(
            name,
            {},
        )

        available = bool(
            signal.get(
                "available",
                False,
            )
        )

        if not available:

            details[name] = {
                "available": False,
                "score": None,
                "weight_used": 0.0,
            }

            continue

        score = clamp(
            signal.get(
                "score",
                0.5,
            )
        )

        weighted_sum += (
            score * weight
        )

        available_weight += weight

        if score > 0.5:
            positive_weight += weight

        elif score < 0.5:
            negative_weight += weight

        details[name] = {
            "available": True,
            "score": score,
            "weight_used": weight,
        }

    coverage = (
        available_weight /
        max(
            sum(weights.values()),
            1e-8,
        )
    )

    if available_weight > 0:
        normalized_score = (
            weighted_sum /
            available_weight
        )
    else:
        normalized_score = 0.5

    # Confidence depends on:
    # 1. evidence coverage
    # 2. distance from neutral
    evidence_strength = abs(
        normalized_score - 0.5
    ) * 2

    confidence = (
        0.5 * evidence_strength +
        0.5 * coverage
    )

    if coverage < 0.25:
        verdict = "INCONCLUSIVE"

    elif normalized_score >= 0.70:
        verdict = "CONSISTENT"

    elif normalized_score <= 0.30:
        verdict = "POTENTIALLY_MISLEADING"

    else:
        verdict = "NEEDS_REVIEW"

    return {
        "verdict": verdict,

        "score": round(
            normalized_score,
            4,
        ),

        "confidence": round(
            clamp(confidence),
            4,
        ),

        "evidence_coverage": round(
            coverage,
            4,
        ),

        "available_sources": int(
            sum(
                1
                for v in details.values()
                if v["available"]
            )
        ),

        "total_sources": len(
            weights
        ),

        "positive_evidence_weight": round(
            positive_weight,
            4,
        ),

        "negative_evidence_weight": round(
            negative_weight,
            4,
        ),

        "signals": details,

        "disclaimer": (
            "Confidence reflects the amount and agreement of "
            "available evidence. It is not a probability that "
            "the image or article is objectively true."
        ),
    }


if __name__ == "__main__":

    example = {
        "forensics": {
            "available": True,
            "score": 0.75,
        },

        "provenance": {
            "available": True,
            "score": 0.80,
        },

        "text_consistency": {
            "available": True,
            "score": 0.70,
        },

        "factcheck": {
            "available": False,
        },

        "source_context": {
            "available": False,
        },
    }

    import json

    print(
        json.dumps(
            calculate_evidence_quality(
                example
            ),
            indent=2,
        )
    )