"""
advanced_forensics.py

Additional image-forensic measurements.

These are measurable forensic features, NOT standalone proof that
an image is manipulated, synthetic, or authentic.
"""

import io
import math
import os

import cv2
import numpy as np
from PIL import Image


# ============================================================
# BASIC IMAGE STATISTICS
# ============================================================

def basic_statistics(path: str) -> dict:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)

    gray = cv2.cvtColor(
        arr.astype(np.uint8),
        cv2.COLOR_RGB2GRAY
    )

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    rgb_mean = {
        "red": float(arr[:, :, 0].mean()),
        "green": float(arr[:, :, 1].mean()),
        "blue": float(arr[:, :, 2].mean()),
    }

    rgb_std = {
        "red": float(arr[:, :, 0].std()),
        "green": float(arr[:, :, 1].std()),
        "blue": float(arr[:, :, 2].std()),
    }

    hsv = cv2.cvtColor(
        arr.astype(np.uint8),
        cv2.COLOR_RGB2HSV
    )

    saturation = float(hsv[:, :, 1].mean())

    return {
        "width": img.width,
        "height": img.height,
        "aspect_ratio": float(img.width / img.height)
        if img.height else None,
        "brightness_mean": brightness,
        "contrast_std": contrast,
        "saturation_mean": saturation,
        "rgb_mean": rgb_mean,
        "rgb_std": rgb_std,
    }


# ============================================================
# ENTROPY
# ============================================================

def image_entropy(path: str) -> float:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return 0.0

    histogram = cv2.calcHist(
        [img],
        [0],
        None,
        [256],
        [0, 256],
    ).flatten()

    total = histogram.sum()

    if total <= 0:
        return 0.0

    probabilities = histogram / total
    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities *
        np.log2(probabilities)
    )

    return float(entropy)


# ============================================================
# NOISE
# ============================================================

def noise_statistics(path: str) -> dict:
    img = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return {
            "noise_std": None,
            "noise_variance": None,
        }

    blurred = cv2.GaussianBlur(
        img,
        (3, 3),
        0
    )

    residual = (
        img.astype(np.float32)
        - blurred.astype(np.float32)
    )

    std = float(np.std(residual))

    return {
        "noise_std": std,
        "noise_variance": float(std ** 2),
    }


# ============================================================
# SHARPNESS
# ============================================================

def sharpness(path: str) -> dict:
    img = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return {
            "laplacian_variance": None
        }

    value = cv2.Laplacian(
        img,
        cv2.CV_64F
    ).var()

    return {
        "laplacian_variance": float(value)
    }


# ============================================================
# EDGE DENSITY
# ============================================================

def edge_density(path: str) -> dict:
    img = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return {
            "edge_density": None,
            "edge_pixels": None,
        }

    edges = cv2.Canny(
        img,
        100,
        200
    )

    edge_pixels = int(
        np.count_nonzero(edges)
    )

    total_pixels = edges.size

    density = (
        edge_pixels / total_pixels
        if total_pixels
        else 0
    )

    return {
        "edge_density": float(density),
        "edge_pixels": edge_pixels,
    }


# ============================================================
# FFT FEATURES
# ============================================================

def fft_statistics(path: str) -> dict:
    img = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return {}

    img = img.astype(np.float32)

    img -= img.mean()

    fft = np.fft.fft2(img)
    fft_shift = np.fft.fftshift(fft)

    magnitude = np.abs(
        fft_shift
    )

    power = magnitude ** 2

    h, w = power.shape

    cy = h // 2
    cx = w // 2

    y, x = np.ogrid[
        :h,
        :w
    ]

    radius = np.sqrt(
        (x - cx) ** 2 +
        (y - cy) ** 2
    )

    max_radius = radius.max()

    if max_radius == 0:
        return {}

    normalized_radius = (
        radius / max_radius
    )

    total_energy = float(
        power.sum()
    )

    low_mask = (
        normalized_radius < 0.25
    )

    mid_mask = (
        (normalized_radius >= 0.25)
        &
        (normalized_radius < 0.50)
    )

    high_mask = (
        normalized_radius >= 0.50
    )

    low_energy = float(
        power[low_mask].sum()
    )

    mid_energy = float(
        power[mid_mask].sum()
    )

    high_energy = float(
        power[high_mask].sum()
    )

    high_ratio = (
        high_energy / total_energy
        if total_energy > 0
        else 0
    )

    return {
        "fft_total_energy": total_energy,
        "fft_low_frequency_energy": low_energy,
        "fft_mid_frequency_energy": mid_energy,
        "fft_high_frequency_energy": high_energy,
        "fft_high_frequency_ratio": float(
            high_ratio
        ),
    }


# ============================================================
# JPEG / ELA
# ============================================================

def ela_statistics(
    path: str,
    quality: int = 90
) -> dict:

    try:

        original = Image.open(
            path
        ).convert("RGB")

        buffer = io.BytesIO()

        original.save(
            buffer,
            format="JPEG",
            quality=quality
        )

        buffer.seek(0)

        recompressed = Image.open(
            buffer
        ).convert("RGB")

        original_arr = np.asarray(
            original
        ).astype(np.int16)

        recompressed_arr = np.asarray(
            recompressed
        ).astype(np.int16)

        if (
            original_arr.shape
            != recompressed_arr.shape
        ):
            return {
                "error": "ELA shape mismatch"
            }

        diff = np.abs(
            original_arr
            - recompressed_arr
        )

        return {
            "ela_mean": float(
                diff.mean()
            ),
            "ela_std": float(
                diff.std()
            ),
            "ela_max": int(
                diff.max()
            ),
            "ela_high_error_fraction": float(
                np.mean(diff > 20)
            ),
        }

    except Exception as exc:

        return {
            "error": str(exc)
        }


# ============================================================
# COLOR DISTRIBUTION
# ============================================================

def color_statistics(path: str) -> dict:

    img = cv2.imread(path)

    if img is None:
        return {}

    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2HSV
    )

    return {
        "hue_mean": float(
            hsv[:, :, 0].mean()
        ),
        "hue_std": float(
            hsv[:, :, 0].std()
        ),
        "saturation_mean": float(
            hsv[:, :, 1].mean()
        ),
        "saturation_std": float(
            hsv[:, :, 1].std()
        ),
        "value_mean": float(
            hsv[:, :, 2].mean()
        ),
        "value_std": float(
            hsv[:, :, 2].std()
        ),
    }


# ============================================================
# JPEG QUANTIZATION
# ============================================================

def jpeg_statistics(path: str) -> dict:

    try:

        image = Image.open(path)

        if image.format != "JPEG":

            return {
                "is_jpeg": False
            }

        quantization = getattr(
            image,
            "quantization",
            None
        )

        if not quantization:

            return {
                "is_jpeg": True,
                "quantization_available": False,
            }

        tables = []

        for table in quantization.values():

            tables.extend(table)

        mean_quantization = (
            float(np.mean(tables))
            if tables
            else None
        )

        return {
            "is_jpeg": True,
            "quantization_available": True,
            "mean_quantization": mean_quantization,
            "max_quantization": (
                int(max(tables))
                if tables
                else None
            ),
            "min_quantization": (
                int(min(tables))
                if tables
                else None
            ),
        }

    except Exception as exc:

        return {
            "error": str(exc)
        }


# ============================================================
# MAIN ANALYZER
# ============================================================

def analyze_image(path: str) -> dict:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Image does not exist: {path}"
        )

    return {
        "file": {
            "path": path,
            "size_bytes": os.path.getsize(path),
        },

        "basic_statistics":
            basic_statistics(path),

        "entropy":
            image_entropy(path),

        "noise":
            noise_statistics(path),

        "sharpness":
            sharpness(path),

        "edges":
            edge_density(path),

        "fft":
            fft_statistics(path),

        "ela":
            ela_statistics(path),

        "color":
            color_statistics(path),

        "jpeg":
            jpeg_statistics(path),
    }


# Compatibility aliases

analyze_image_file = analyze_image
run_forensics = analyze_image