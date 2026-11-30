"""
provenance_graph.py

Builds a graph of image reuse based on SHA256, pHash and dHash.

Nodes:
    news images

Edges:
    exact duplicate
    perceptual duplicate
    visually similar

This allows research analysis of how an image propagates across
different news sources.
"""

import json
from collections import defaultdict


def hamming_distance(hash_a, hash_b):
    if not hash_a or not hash_b:
        return None

    try:
        return bin(
            int(hash_a, 16) ^
            int(hash_b, 16)
        ).count("1")
    except Exception:
        return None


def classify_hash_match(
    image_a,
    image_b,
    phash_threshold=8,
    dhash_threshold=8,
):
    """
    Returns:
        exact_duplicate
        perceptual_duplicate
        similar
        different
    """

    if (
        image_a.get("sha256")
        and
        image_a.get("sha256")
        ==
        image_b.get("sha256")
    ):
        return "exact_duplicate"

    p_dist = hamming_distance(
        image_a.get("phash"),
        image_b.get("phash"),
    )

    d_dist = hamming_distance(
        image_a.get("dhash"),
        image_b.get("dhash"),
    )

    if (
        p_dist is not None
        and
        d_dist is not None
        and
        p_dist <= phash_threshold
        and
        d_dist <= dhash_threshold
    ):
        return "perceptual_duplicate"

    if (
        p_dist is not None
        and
        p_dist <= phash_threshold * 2
    ):
        return "similar"

    return "different"


def build_provenance_graph(
    images,
    phash_threshold=8,
    dhash_threshold=8,
):
    """
    images should be dictionaries containing:

        id
        article_id
        sha256
        phash
        dhash
    """

    nodes = []
    edges = []

    for image in images:

        nodes.append({
            "id": image.get("id"),
            "article_id": image.get(
                "article_id"
            ),
        })

    for i in range(
        len(images)
    ):

        for j in range(
            i + 1,
            len(images),
        ):

            a = images[i]
            b = images[j]

            relation = classify_hash_match(
                a,
                b,
                phash_threshold,
                dhash_threshold,
            )

            if relation == "different":
                continue

            edges.append({
                "source": a.get("id"),
                "target": b.get("id"),
                "relation": relation,
                "phash_distance": hamming_distance(
                    a.get("phash"),
                    b.get("phash"),
                ),
                "dhash_distance": hamming_distance(
                    a.get("dhash"),
                    b.get("dhash"),
                ),
            })

    degree = defaultdict(int)

    for edge in edges:
        degree[
            edge["source"]
        ] += 1

        degree[
            edge["target"]
        ] += 1

    for node in nodes:
        node["reuse_degree"] = degree[
            node["id"]
        ]

    return {
        "nodes": nodes,
        "edges": edges,
        "statistics": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "exact_duplicates": sum(
                e["relation"]
                == "exact_duplicate"
                for e in edges
            ),
            "perceptual_duplicates": sum(
                e["relation"]
                == "perceptual_duplicate"
                for e in edges
            ),
            "similar_pairs": sum(
                e["relation"]
                == "similar"
                for e in edges
            ),
        },
    }


def save_graph(graph, output_path):
    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            graph,
            f,
            indent=2,
        )


if __name__ == "__main__":

    # Small standalone test.
    sample = [
        {
            "id": 1,
            "article_id": 10,
            "sha256": "abc",
            "phash": "f0",
            "dhash": "aa",
        },
        {
            "id": 2,
            "article_id": 11,
            "sha256": "abc",
            "phash": "f0",
            "dhash": "aa",
        },
    ]

    graph = build_provenance_graph(
        sample
    )

    print(
        json.dumps(
            graph,
            indent=2,
        )
    )