"""
robustness_experiment.py

Creates controlled versions of an image to study robustness of
image-forensic signals under realistic transformations.

Transformations:
    - JPEG compression
    - resize
    - crop
    - Gaussian blur
    - Gaussian noise
    - brightness change
    - contrast change
    - rotation
    - screenshot-like border
    - text overlay
    - watermark
    - metadata stripping

The experiment measures how forensic features change.

This is an experiment module, not a truth detector.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from advanced_forensics import extract_advanced_features


def load_rgb(path):
    return np.array(
        Image.open(path).convert("RGB")
    )


def save_rgb(image, path, quality=95):
    Image.fromarray(
        image.astype(np.uint8)
    ).save(
        path,
        quality=quality,
    )


# ---------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------

def jpeg_compression(image, quality=40):
    buffer = cv2.imencode(
        ".jpg",
        cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR,
        ),
        [
            cv2.IMWRITE_JPEG_QUALITY,
            quality,
        ],
    )[1]

    result = cv2.imdecode(
        buffer,
        cv2.IMREAD_COLOR,
    )

    return cv2.cvtColor(
        result,
        cv2.COLOR_BGR2RGB,
    )


def resize_roundtrip(image, scale=0.5):
    h, w = image.shape[:2]

    small = cv2.resize(
        image,
        (
            max(1, int(w * scale)),
            max(1, int(h * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )

    return cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )


def center_crop(image, fraction=0.8):
    h, w = image.shape[:2]

    new_h = int(h * fraction)
    new_w = int(w * fraction)

    y1 = (h - new_h) // 2
    x1 = (w - new_w) // 2

    cropped = image[
        y1:y1 + new_h,
        x1:x1 + new_w,
    ]

    return cv2.resize(
        cropped,
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )


def gaussian_blur(image, sigma=2):
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigma,
    )


def gaussian_noise(image, sigma=15):
    noise = np.random.normal(
        0,
        sigma,
        image.shape,
    )

    result = (
        image.astype(np.float32) +
        noise
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def brightness_shift(image, value=30):
    result = image.astype(
        np.int16
    ) + value

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def contrast_shift(image, factor=1.3):
    result = (
        image.astype(np.float32) -
        127.5
    ) * factor + 127.5

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def rotation(image, angle=5):
    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        angle,
        1.0,
    )

    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REFLECT,
    )


def screenshot_simulation(image):
    h, w = image.shape[:2]

    border = max(
        5,
        int(min(h, w) * 0.03),
    )

    result = cv2.copyMakeBorder(
        image,
        border,
        border,
        border,
        border,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30),
    )

    return cv2.resize(
        result,
        (w, h),
    )


def text_overlay(image):
    pil = Image.fromarray(
        image
    )

    draw = ImageDraw.Draw(
        pil
    )

    text = "NEWS IMAGE"

    draw.rectangle(
        (10, 10, 180, 45),
        fill=(0, 0, 0),
    )

    draw.text(
        (20, 18),
        text,
        fill=(255, 255, 255),
    )

    return np.array(pil)


def watermark(image):
    pil = Image.fromarray(
        image
    ).convert("RGBA")

    overlay = Image.new(
        "RGBA",
        pil.size,
        (255, 255, 255, 0),
    )

    draw = ImageDraw.Draw(
        overlay
    )

    w, h = pil.size

    draw.text(
        (
            int(w * 0.65),
            int(h * 0.90),
        ),
        "VERIFY",
        fill=(255, 255, 255, 90),
    )

    return np.array(
        Image.alpha_composite(
            pil,
            overlay,
        ).convert("RGB")
    )


def metadata_strip(image, output_path):
    """
    Save through PIL without copying metadata.
    """

    Image.fromarray(
        image
    ).save(
        output_path,
        format="JPEG",
        quality=95,
    )


# ---------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------

TRANSFORMS = {
    "original": lambda x: x,
    "jpeg_q40": lambda x: jpeg_compression(x, 40),
    "jpeg_q20": lambda x: jpeg_compression(x, 20),
    "resize": lambda x: resize_roundtrip(x, 0.5),
    "crop": lambda x: center_crop(x, 0.8),
    "blur": lambda x: gaussian_blur(x, 2),
    "noise": lambda x: gaussian_noise(x, 15),
    "brightness": lambda x: brightness_shift(x, 30),
    "contrast": lambda x: contrast_shift(x, 1.3),
    "rotation": lambda x: rotation(x, 5),
    "screenshot": screenshot_simulation,
    "text_overlay": text_overlay,
    "watermark": watermark,
}


def run_experiment(
    image_path,
    output_dir="reports/robustness",
):
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    image = load_rgb(
        image_path
    )

    results = []

    original_path = os.path.join(
        output_dir,
        "original.jpg",
    )

    save_rgb(
        image,
        original_path,
    )

    baseline = extract_advanced_features(
        original_path
    )

    for name, transform in TRANSFORMS.items():

        transformed = transform(
            image.copy()
        )

        output_path = os.path.join(
            output_dir,
            f"{name}.jpg",
        )

        save_rgb(
            transformed,
            output_path,
            quality=95,
        )

        features = extract_advanced_features(
            output_path
        )

        result = {
            "transform": name,
            "image": output_path,
            "features": features,
        }

        # Feature drift relative to original.
        drift = {}

        for key, value in baseline.items():

            if (
                isinstance(value, (int, float))
                and key in features
                and isinstance(
                    features[key],
                    (int, float),
                )
            ):
                denominator = (
                    abs(float(value)) +
                    1e-8
                )

                drift[key] = abs(
                    float(features[key]) -
                    float(value)
                ) / denominator

        result["relative_feature_drift"] = drift

        results.append(
            result
        )

    report_path = os.path.join(
        output_dir,
        "robustness_results.json",
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        help="Input image",
    )

    parser.add_argument(
        "--output",
        default="reports/robustness",
    )

    args = parser.parse_args()

    results = run_experiment(
        args.image,
        args.output,
    )

    print(
        f"Completed {len(results)} robustness conditions."
    )