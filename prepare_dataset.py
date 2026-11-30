"""
prepare_dataset.py

Helper script to sort a downloaded dataset (e.g. the Kaggle
"dalle-recognition-dataset") into the folder structure expected by
dataset.py:

    data/real/
    data/ai_generated/

Kaggle dataset zips vary in internal naming (REAL/FAKE, human/ai,
per-generator subfolders like dalle/midjourney, etc.), so this script scans
the extracted folder, guesses which subfolders are "real" vs "ai_generated"
based on common keyword patterns, and copies (not moves, so your original
download stays untouched) matching images into data/real and
data/ai_generated.

Usage:
    1. Download and extract the Kaggle dataset somewhere, e.g. ~/Downloads/dalle-recognition-dataset/
    2. python prepare_dataset.py --source ~/Downloads/dalle-recognition-dataset --dest data
    3. Check the printed summary — if a folder was misclassified or skipped,
       adjust REAL_KEYWORDS / AI_KEYWORDS below and re-run.
"""

import argparse
import os
import shutil

from PIL import Image

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Images with a longest side above this get skipped during copy rather than
# silently included. dataset.py caps resolution before laundering at
# training time regardless, but flagging outliers here means you find out
# about a 14000px scan at dataset-prep time, not 638 batches into a run.
MAX_SOURCE_DIM = 8000

# Keywords used to guess whether a subfolder contains real or AI-generated
# images, based on its folder name. Edit these if your extracted dataset
# uses different naming than what's listed here.
REAL_KEYWORDS = ["real", "human", "photo", "genuine"]
AI_KEYWORDS = ["ai", "fake", "dalle", "midjourney", "generated", "synthetic"]


def classify_folder_name(folder_name: str) -> str:
    """
    Guess whether a folder name refers to real or AI-generated images.

    Returns:
        "real", "ai_generated", or "unknown"
    """
    name_lower = folder_name.lower()

    if any(keyword in name_lower for keyword in AI_KEYWORDS):
        return "ai_generated"
    if any(keyword in name_lower for keyword in REAL_KEYWORDS):
        return "real"
    return "unknown"


def find_image_folders(source_dir: str) -> dict:
    """
    Walk the source directory and group folders that directly contain image
    files by their classified label.

    Returns:
        dict mapping label -> list of folder paths
        (label is "real", "ai_generated", or "unknown")
    """
    grouped = {"real": [], "ai_generated": [], "unknown": []}

    for root, _dirs, files in os.walk(source_dir):
        image_files = [f for f in files if f.lower().endswith(VALID_EXTENSIONS)]
        if not image_files:
            continue  # this folder has no images directly inside it, skip

        folder_name = os.path.basename(root)
        label = classify_folder_name(folder_name)
        grouped[label].append(root)

    return grouped


def copy_images(folders: list, dest_dir: str, prefix: str) -> int:
    """
    Copy all valid images from the given list of source folders into
    dest_dir, renaming files with a prefix + running index to avoid
    filename collisions across folders (e.g. multiple folders each
    containing "image1.jpg").

    Skips (with a warning) any file that's unreadable or whose longest side
    exceeds MAX_SOURCE_DIM, so outliers are caught here instead of causing
    an ArrayMemoryError deep into a training run later.

    Returns:
        Number of images copied.
    """
    os.makedirs(dest_dir, exist_ok=True)
    count = 0

    for folder in folders:
        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith(VALID_EXTENSIONS):
                continue
            src_path = os.path.join(folder, filename)

            try:
                with Image.open(src_path) as im:
                    w, h = im.size
            except Exception as exc:
                print(f"[WARN] skipping unreadable image: {src_path} ({exc})")
                continue

            if max(w, h) > MAX_SOURCE_DIM:
                print(f"[WARN] skipping oversized image: {src_path} ({w}x{h})")
                continue

            ext = os.path.splitext(filename)[1]
            dest_filename = f"{prefix}_{count:05d}{ext}"
            dest_path = os.path.join(dest_dir, dest_filename)
            shutil.copy2(src_path, dest_path)
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(
        description="Auto-sort a downloaded AI-vs-real image dataset into data/real and data/ai_generated"
    )
    parser.add_argument("--source", type=str, required=True, help="Path to the extracted Kaggle dataset folder")
    parser.add_argument("--dest", type=str, default="data", help="Destination base folder (default: data)")
    args = parser.parse_args()

    if not os.path.isdir(args.source):
        raise FileNotFoundError(f"Source folder not found: {args.source}")

    grouped = find_image_folders(args.source)

    print("[SCAN RESULT]")
    print(f"  Real-labeled folders found:         {len(grouped['real'])}")
    print(f"  AI-generated-labeled folders found: {len(grouped['ai_generated'])}")
    print(f"  Unrecognized folders (skipped):     {len(grouped['unknown'])}")

    if grouped["unknown"]:
        print("\n[WARNING] Could not confidently classify these folders — "
              "their images were NOT copied. Rename them or add a matching "
              "keyword to REAL_KEYWORDS / AI_KEYWORDS at the top of this "
              "script, then re-run:")
        for folder in grouped["unknown"]:
            print(f"    - {folder}")

    real_dest = os.path.join(args.dest, "real")
    ai_dest = os.path.join(args.dest, "ai_generated")

    real_count = copy_images(grouped["real"], real_dest, prefix="real")
    ai_count = copy_images(grouped["ai_generated"], ai_dest, prefix="ai")

    print("\n[DONE]")
    print(f"  Copied {real_count} images -> {real_dest}")
    print(f"  Copied {ai_count} images -> {ai_dest}")

    if real_count == 0 or ai_count == 0:
        print(
            "\n[NOTE] One of the classes has zero images. Check the "
            "'unknown' folders above and the keyword lists at the top of "
            "this script."
        )


if __name__ == "__main__":
    main()