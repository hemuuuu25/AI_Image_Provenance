"""
create_research_dataset.py

Creates a CSV manifest for a research evaluation dataset.

The user labels each source image as one of:

    real
    misleading
    manipulated
    ai_generated
    unknown

The script does NOT invent labels.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


def sha256_file(path):
    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def create_manifest(
    image_directory,
    output_csv,
):
    image_directory = Path(
        image_directory
    )

    files = []

    for path in image_directory.rglob("*"):

        if (
            path.is_file()
            and
            path.suffix.lower()
            in IMAGE_EXTENSIONS
        ):
            files.append(path)

    files.sort()

    os.makedirs(
        os.path.dirname(
            output_csv
        ) or ".",
        exist_ok=True,
    )

    with open(
        output_csv,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "sha256",
                "label",
                "source",
                "notes",
            ],
        )

        writer.writeheader()

        for path in files:

            writer.writerow({
                "image_path": str(
                    path
                ),

                "sha256": sha256_file(
                    path
                ),

                "label": "unknown",

                "source": "",

                "notes": "",
            })

    print(
        f"Created manifest with "
        f"{len(files)} images:"
    )

    print(
        output_csv
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "directory",
        help="Directory containing research images",
    )

    parser.add_argument(
        "--output",
        default="reports/research_dataset.csv",
    )

    args = parser.parse_args()

    create_manifest(
        args.directory,
        args.output,
    )