"""
run_research_suite.py

Runs the non-destructive research-analysis components.

This creates:
    reports/
        robustness/
        evaluation_metrics.json
        ablation_results.csv
        source_analysis.json

It does NOT fabricate experimental results.
"""

import argparse
import os

from robustness_experiment import (
    run_experiment,
)

from create_research_dataset import (
    create_manifest,
)

from ablation_plan import (
    create_ablation_csv,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Representative image for robustness experiment",
    )

    parser.add_argument(
        "--dataset",
        default="data/images",
        help="Research image directory",
    )

    args = parser.parse_args()

    os.makedirs(
        "reports",
        exist_ok=True,
    )

    print(
        "\n[1/3] Creating research dataset manifest..."
    )

    create_manifest(
        args.dataset,
        "reports/research_dataset.csv",
    )

    print(
        "\n[2/3] Creating ablation-study template..."
    )

    create_ablation_csv(
        "reports/ablation_results.csv"
    )

    print(
        "\n[3/3] Running robustness experiment..."
    )

    run_experiment(
        args.image,
        "reports/robustness",
    )

    print(
        "\nResearch suite completed."
    )

    print(
        "\nGenerated:"
    )

    print(
        "  reports/research_dataset.csv"
    )

    print(
        "  reports/ablation_results.csv"
    )

    print(
        "  reports/robustness/robustness_results.json"
    )


if __name__ == "__main__":
    main()