#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/Library/Fonts/Times New Roman Bold.ttf",
]

LEVELS = {
    "mild": {
        "illumination_factor": 0.7,
        "motion_kernel": 7,
        "gaussian_sigma": 10.0,
        "rain_density": 0.0010,
        "rain_length": 14,
        "rain_width": 1,
        "rain_blur": 1.1,
        "rain_alpha": 0.15,
        "rain_brightness": 0.95,
    },
    "moderate": {
        "illumination_factor": 0.5,
        "motion_kernel": 13,
        "gaussian_sigma": 20.0,
        "rain_density": 0.0018,
        "rain_length": 22,
        "rain_width": 1,
        "rain_blur": 1.5,
        "rain_alpha": 0.22,
        "rain_brightness": 0.90,
    },
    "severe": {
        "illumination_factor": 0.3,
        "motion_kernel": 21,
        "gaussian_sigma": 30.0,
        "rain_density": 0.0030,
        "rain_length": 30,
        "rain_width": 2,
        "rain_blur": 2.0,
        "rain_alpha": 0.30,
        "rain_brightness": 0.85,
    },
}

CORRUPTIONS = ("gaussian_noise", "illumination", "motion_blur", "rain")
CORRUPTION_TITLES = {
    "gaussian_noise": "Gaussian Noise",
    "illumination": "Illumination\nVariation",
    "motion_blur": "Motion Blur",
    "rain": "Rain\nDegradation",
}
COLUMN_LABELS = ["Mild", "Moderate", "Severe"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic corrupted test sets for robustness evaluation."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/Volumes/SSD/yolo_coffee_0404/coffee_datav3_640p"),
        help="Path to the original YOLO dataset root.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/Volumes/SSD/yolo_coffee_0404/coffee_datav3_640p_corrupted_test"),
        help="Path to the generated corrupted test-set root.",
    )
    return parser.parse_args()


def image_files(images_dir: Path) -> list[Path]:
    return sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def seed_for(name: str, corruption: str, level: str) -> int:
    digest = hashlib.sha256(f"{name}|{corruption}|{level}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def clip_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, 255).astype(np.uint8)


def convolve_rgb(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad_h = kernel.shape[0] // 2
    pad_w = kernel.shape[1] // 2
    padded = np.pad(arr.astype(np.float32), ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel.shape[0], kernel.shape[1]), axis=(0, 1)
    )
    out = np.tensordot(windows, kernel.astype(np.float32), axes=([3, 4], [0, 1]))
    return clip_uint8(out)


def apply_illumination(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(factor)


def apply_gaussian_noise(image: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape)
    return Image.fromarray(clip_uint8(arr + noise))


def motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    size = max(3, size | 1)
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)
    angle = math.radians(angle_deg)
    dx = math.cos(angle)
    dy = math.sin(angle)
    for i in range(size):
        x = center + (i - center) * dx
        y = center + (i - center) * dy
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < size and 0 <= yi < size:
            kernel[yi, xi] = 1.0
    total = kernel.sum()
    if total == 0:
        kernel[center, :] = 1.0
        total = kernel.sum()
    return kernel / total


def apply_motion_blur(image: Image.Image, kernel_size: int, rng: np.random.Generator) -> Image.Image:
    angle = float(rng.uniform(-25.0, 25.0))
    kernel = motion_kernel(kernel_size, angle)
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(convolve_rgb(arr, kernel))


def rain_mask(
    width: int,
    height: int,
    density: float,
    length: int,
    line_width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.float32)
    num_drops = max(1, int(width * height * density))
    angle = math.radians(-18)
    dx = math.cos(angle)
    dy = math.sin(angle)
    for _ in range(num_drops):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        for step in range(length):
            x = int(round(x0 + step * dx))
            y = int(round(y0 + step * dy))
            if 0 <= x < width and 0 <= y < height:
                half = max(0, line_width // 2)
                x1 = max(0, x - half)
                x2 = min(width, x + half + 1)
                y1 = max(0, y - half)
                y2 = min(height, y + half + 1)
                mask[y1:y2, x1:x2] = 1.0
    return mask


def apply_rain(
    image: Image.Image,
    params: dict[str, float],
    rng: np.random.Generator,
) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.asarray(ImageEnhance.Brightness(rgb).enhance(params["rain_brightness"]), dtype=np.float32)
    mask = rain_mask(
        width=rgb.width,
        height=rgb.height,
        density=params["rain_density"],
        length=int(params["rain_length"]),
        line_width=int(params["rain_width"]),
        rng=rng,
    )
    mask_img = Image.fromarray(clip_uint8(mask * 255.0))
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(params["rain_blur"])))
    mask_arr = np.asarray(mask_img, dtype=np.float32) / 255.0
    streak = np.full_like(arr, 235.0)
    alpha = (mask_arr * float(params["rain_alpha"]))[:, :, None]
    out = arr * (1.0 - alpha) + streak * alpha
    return Image.fromarray(clip_uint8(out))


def corrupt_image(
    image: Image.Image,
    corruption: str,
    level: str,
    rng: np.random.Generator,
) -> Image.Image:
    params = LEVELS[level]
    if corruption == "illumination":
        return apply_illumination(image, float(params["illumination_factor"]))
    if corruption == "gaussian_noise":
        return apply_gaussian_noise(image, float(params["gaussian_sigma"]), rng)
    if corruption == "motion_blur":
        return apply_motion_blur(image, int(params["motion_kernel"]), rng)
    if corruption == "rain":
        return apply_rain(image, params, rng)
    raise ValueError(f"Unsupported corruption: {corruption}")


def ensure_labels(src_labels_dir: Path, dst_labels_dir: Path) -> int:
    dst_labels_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for label_path in sorted(src_labels_dir.glob("*.txt")):
        shutil.copy2(label_path, dst_labels_dir / label_path.name)
        count += 1
    return count


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def create_showcase_image(
    original_path: Path,
    output_path: Path,
    corruption: str,
) -> None:
    stages = [("mild", "mild"), ("moderate", "moderate"), ("severe", "severe")]
    with Image.open(original_path) as base_img:
        base_rgb = base_img.convert("RGB")
        width, height = base_rgb.size
        header_h = 36
        pad = 12
        canvas = Image.new("RGB", (len(stages) * width + (len(stages) + 1) * pad, height + header_h + 2 * pad), "white")
        draw = ImageDraw.Draw(canvas)
        for idx, (label, level) in enumerate(stages):
            x = pad + idx * (width + pad)
            y = pad + header_h
            if level is None:
                frame = base_rgb
            else:
                rng = np.random.default_rng(seed_for(original_path.name, corruption, level))
                frame = corrupt_image(base_rgb, corruption, level, rng)
            canvas.paste(frame, (x, y))
            draw.text((x, pad), label, fill="black")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path)


def create_showcases(src_images_dir: Path, output_root: Path) -> None:
    images = image_files(src_images_dir)[:2]
    showcase_root = output_root / "showcases"
    for corruption in CORRUPTIONS:
        for idx, image_path in enumerate(images, start=1):
            output_path = showcase_root / corruption / f"sample_{idx}.png"
            create_showcase_image(image_path, output_path, corruption)


def create_combined_overview(src_images_dir: Path, output_root: Path) -> None:
    images = image_files(src_images_dir)[:2]
    if len(images) < 2:
        return

    with Image.open(images[0]) as ref_img:
        ref_rgb = ref_img.convert("RGB")
        width, height = ref_rgb.size

    left_w = 230
    title_h = 44
    header_h = 56
    row_gap = 12
    col_gap = 10
    section_gap = 0
    outer_pad = 18
    total_w = left_w + 6 * width + 5 * col_gap + 2 * outer_pad
    total_h = title_h + header_h + 4 * height + 3 * row_gap + 2 * outer_pad

    canvas = Image.new("RGB", (total_w, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(30)
    label_font = load_font(28)
    col_font = load_font(22)

    y_title = outer_pad
    y_header = outer_pad + title_h
    x0 = outer_pad + left_w

    for group_idx, case_label in enumerate(("Case1", "Case2")):
        group_x = x0 + group_idx * (3 * width + 3 * col_gap)
        bbox = draw.textbbox((0, 0), case_label, font=title_font)
        draw.text(
            (group_x + (3 * width + 2 * col_gap - (bbox[2] - bbox[0])) / 2, y_title),
            case_label,
            fill="black",
            font=title_font,
        )
        for col, label in enumerate(COLUMN_LABELS):
            x = group_x + col * (width + col_gap) + width // 2
            bbox = draw.textbbox((0, 0), label, font=col_font)
            draw.text((x - (bbox[2] - bbox[0]) / 2, y_header), label, fill="black", font=col_font)

    for row_idx, corruption in enumerate(CORRUPTIONS):
        row_y = outer_pad + title_h + header_h + row_idx * (height + row_gap)
        title = CORRUPTION_TITLES[corruption]
        lines = title.split("\n")
        line_bboxes = [draw.textbbox((0, 0), line, font=label_font) for line in lines]
        total_text_h = sum(b[3] - b[1] for b in line_bboxes) + (len(lines) - 1) * 2
        text_y = row_y + (height - total_text_h) / 2 - 4
        for line, bbox in zip(lines, line_bboxes):
            draw.text(
                (outer_pad + 8, text_y),
                line,
                fill="black",
                font=label_font,
            )
            text_y += (bbox[3] - bbox[1]) + 2

        for case_idx, image_path in enumerate(images):
            with Image.open(image_path) as base_img:
                base_rgb = base_img.convert("RGB")
                for col, level in enumerate(("mild", "moderate", "severe")):
                    x = x0 + (case_idx * 3 + col) * (width + col_gap)
                    rng = np.random.default_rng(seed_for(image_path.name, corruption, level))
                    frame = corrupt_image(base_rgb, corruption, level, rng)
                    canvas.paste(frame, (x, row_y))

    out_path = output_root / "showcases" / "figure7_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_metadata(output_root: Path, image_count: int, label_count: int) -> None:
    metadata = {
        "source_dataset": "coffee_datav2/test",
        "image_count": image_count,
        "label_count": label_count,
        "corruptions": {
            "gaussian_noise": {
                "mild": {"sigma": LEVELS["mild"]["gaussian_sigma"]},
                "moderate": {"sigma": LEVELS["moderate"]["gaussian_sigma"]},
                "severe": {"sigma": LEVELS["severe"]["gaussian_sigma"]},
            },
            "illumination": {
                "mild": {"brightness_factor": LEVELS["mild"]["illumination_factor"]},
                "moderate": {"brightness_factor": LEVELS["moderate"]["illumination_factor"]},
                "severe": {"brightness_factor": LEVELS["severe"]["illumination_factor"]},
            },
            "motion_blur": {
                "mild": {"kernel_size": LEVELS["mild"]["motion_kernel"]},
                "moderate": {"kernel_size": LEVELS["moderate"]["motion_kernel"]},
                "severe": {"kernel_size": LEVELS["severe"]["motion_kernel"]},
            },
            "rain": {
                "mild": {
                    "density": LEVELS["mild"]["rain_density"],
                    "length": LEVELS["mild"]["rain_length"],
                    "alpha": LEVELS["mild"]["rain_alpha"],
                    "brightness_factor": LEVELS["mild"]["rain_brightness"],
                },
                "moderate": {
                    "density": LEVELS["moderate"]["rain_density"],
                    "length": LEVELS["moderate"]["rain_length"],
                    "alpha": LEVELS["moderate"]["rain_alpha"],
                    "brightness_factor": LEVELS["moderate"]["rain_brightness"],
                },
                "severe": {
                    "density": LEVELS["severe"]["rain_density"],
                    "length": LEVELS["severe"]["rain_length"],
                    "alpha": LEVELS["severe"]["rain_alpha"],
                    "brightness_factor": LEVELS["severe"]["rain_brightness"],
                },
            },
        },
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    test_root = args.dataset_root / "test"
    src_images_dir = test_root / "images"
    src_labels_dir = test_root / "labels"

    if not src_images_dir.is_dir() or not src_labels_dir.is_dir():
        raise SystemExit(f"Expected test/images and test/labels under {args.dataset_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    images = image_files(src_images_dir)
    label_count = 0

    for corruption in CORRUPTIONS:
        for level in LEVELS:
            dst_images_dir = args.output_root / corruption / level / "images"
            dst_labels_dir = args.output_root / corruption / level / "labels"
            dst_images_dir.mkdir(parents=True, exist_ok=True)
            label_count = ensure_labels(src_labels_dir, dst_labels_dir)

            for image_path in images:
                rng = np.random.default_rng(seed_for(image_path.name, corruption, level))
                with Image.open(image_path) as img:
                    corrupted = corrupt_image(img, corruption, level, rng)
                    corrupted.save(dst_images_dir / image_path.name)

    create_showcases(src_images_dir, args.output_root)
    create_combined_overview(src_images_dir, args.output_root)
    write_metadata(args.output_root, len(images), label_count)
    print(f"Generated corrupted test sets in: {args.output_root}")
    print(f"Images per split: {len(images)}")
    print(f"Labels per split: {label_count}")


if __name__ == "__main__":
    main()
