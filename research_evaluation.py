"""
research_evaluation.py

Evaluation utilities for the research paper.

Input CSV format:

image_path,label,prediction

Labels and predictions must be:

    consistent
    misleading
    review
    inconclusive

The script calculates:
    accuracy
    precision
    recall
    F1
    confusion matrix
    false positive rate
    false negative rate
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


VALID_LABELS = [
    "consistent",
    "misleading",
    "review",
    "inconclusive",
]


def safe_divide(
    numerator,
    denominator,
):
    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_metrics(
    y_true,
    y_pred,
):
    y_true = np.array(
        y_true
    )

    y_pred = np.array(
        y_pred
    )

    labels = VALID_LABELS

    matrix = np.zeros(
        (
            len(labels),
            len(labels),
        ),
        dtype=int,
    )

    index = {
        label: i
        for i, label
        in enumerate(labels)
    }

    for true, pred in zip(
        y_true,
        y_pred,
    ):

        if (
            true in index
            and
            pred in index
        ):
            matrix[
                index[true],
                index[pred]
            ] += 1

    total = np.sum(matrix)

    accuracy = (
        np.trace(matrix) /
        total
        if total > 0
        else 0.0
    )

    per_class = {}

    for i, label in enumerate(
        labels
    ):

        tp = matrix[i, i]

        fp = (
            np.sum(
                matrix[:, i]
            ) - tp
        )

        fn = (
            np.sum(
                matrix[i, :]
            ) - tp
        )

        precision = safe_divide(
            tp,
            tp + fp,
        )

        recall = safe_divide(
            tp,
            tp + fn,
        )

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall,
        )

        per_class[label] = {
            "precision": round(
                precision,
                4,
            ),

            "recall": round(
                recall,
                4,
            ),

            "f1": round(
                f1,
                4,
            ),

            "support": int(
                np.sum(
                    matrix[i, :]
                )
            ),
        }

    # Binary misleading-vs-not-misleading analysis.
    true_misleading = (
        y_true == "misleading"
    )

    pred_misleading = (
        y_pred == "misleading"
    )

    tp = np.sum(
        true_misleading &
        pred_misleading
    )

    fp = np.sum(
        ~true_misleading &
        pred_misleading
    )

    tn = np.sum(
        ~true_misleading &
        ~pred_misleading
    )

    fn = np.sum(
        true_misleading &
        ~pred_misleading
    )

    fpr = safe_divide(
        fp,
        fp + tn,
    )

    fnr = safe_divide(
        fn,
        fn + tp,
    )

    return {
        "sample_count": int(total),

        "accuracy": round(
            float(accuracy),
            4,
        ),

        "false_positive_rate": round(
            float(fpr),
            4,
        ),

        "false_negative_rate": round(
            float(fnr),
            4,
        ),

        "per_class": per_class,

        "confusion_matrix": matrix.tolist(),

        "confusion_matrix_labels": labels,
    }


def evaluate_csv(
    csv_path,
    output_path,
):
    df = pd.read_csv(
        csv_path
    )

    required = {
        "label",
        "prediction",
    }

    missing = required - set(
        df.columns
    )

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    df = df.dropna(
        subset=[
            "label",
            "prediction",
        ]
    )

    y_true = (
        df["label"]
        .astype(str)
        .str.lower()
        .str.strip()
        .tolist()
    )

    y_pred = (
        df["prediction"]
        .astype(str)
        .str.lower()
        .str.strip()
        .tolist()
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    os.makedirs(
        os.path.dirname(
            output_path
        ) or ".",
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
        )

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "csv",
        help="Evaluation CSV",
    )

    parser.add_argument(
        "--output",
        default="reports/evaluation_metrics.json",
    )

    args = parser.parse_args()

    evaluate_csv(
        args.csv,
        args.output,
    )