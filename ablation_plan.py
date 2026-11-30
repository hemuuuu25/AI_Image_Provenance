"""
ablation_plan.py

Creates a standardized ablation-study configuration.

The actual scores must come from experiments.
This script never fabricates results.

Research configurations:

A0: Forensics only
A1: Forensics + Provenance
A2: Forensics + Text
A3: Forensics + Fact-check
A4: Forensics + Provenance + Text
A5: Full multimodal evidence
"""

import csv
import os


CONFIGURATIONS = [
    {
        "id": "A0",
        "name": "Forensics Only",
        "forensics": 1,
        "provenance": 0,
        "text": 0,
        "factcheck": 0,
        "source_context": 0,
    },
    {
        "id": "A1",
        "name": "Forensics + Provenance",
        "forensics": 1,
        "provenance": 1,
        "text": 0,
        "factcheck": 0,
        "source_context": 0,
    },
    {
        "id": "A2",
        "name": "Forensics + Text",
        "forensics": 1,
        "provenance": 0,
        "text": 1,
        "factcheck": 0,
        "source_context": 0,
    },
    {
        "id": "A3",
        "name": "Forensics + Fact-check",
        "forensics": 1,
        "provenance": 0,
        "text": 0,
        "factcheck": 1,
        "source_context": 0,
    },
    {
        "id": "A4",
        "name": "Forensics + Provenance + Text",
        "forensics": 1,
        "provenance": 1,
        "text": 1,
        "factcheck": 0,
        "source_context": 0,
    },
    {
        "id": "A5",
        "name": "Full Multimodal Evidence",
        "forensics": 1,
        "provenance": 1,
        "text": 1,
        "factcheck": 1,
        "source_context": 1,
    },
]


def create_ablation_csv(
    output="reports/ablation_results.csv"
):
    os.makedirs(
        os.path.dirname(output)
        or ".",
        exist_ok=True,
    )

    fieldnames = [
        "configuration_id",
        "configuration",
        "forensics",
        "provenance",
        "text",
        "factcheck",
        "source_context",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_negative_rate",
    ]

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for config in CONFIGURATIONS:

            writer.writerow({
                "configuration_id":
                    config["id"],

                "configuration":
                    config["name"],

                "forensics":
                    config["forensics"],

                "provenance":
                    config["provenance"],

                "text":
                    config["text"],

                "factcheck":
                    config["factcheck"],

                "source_context":
                    config["source_context"],

                "accuracy": "",

                "precision": "",

                "recall": "",

                "f1": "",

                "false_positive_rate": "",

                "false_negative_rate": "",
            })

    print(
        f"Created: {output}"
    )


if __name__ == "__main__":
    create_ablation_csv()