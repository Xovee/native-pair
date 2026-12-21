#!/usr/bin/env python3
"""Extract frozen L2-normalized CLIP ViT-L/14 text and image features."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisis_pair.features import FeatureIntegrityError  # noqa: E402

MODEL_ID = "openai/clip-vit-large-patch14"
MODEL_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
FEATURE_DIMENSION = 768
TEXT_BATCH_SIZE = 256
IMAGE_BATCH_SIZE = 96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "prepared" / "manifest_informative.tsv",
        help="Prepared manifest TSV (both CrisisMMD tasks share identical post identities).",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Root directory against which manifest image_relpath values are resolved.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "features",
        help="Destination directory for index.csv, text_features.npy, and image_features.npy.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Optional local directory containing the pinned CLIP ViT-L/14 snapshot.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Optional Hugging Face download/cache directory.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--text-batch-size", type=int, default=TEXT_BATCH_SIZE)
    parser.add_argument("--image-batch-size", type=int, default=IMAGE_BATCH_SIZE)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--expected-rows", type=int, default=17912)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _load_manifest(path: Path, expected_rows: int) -> pd.DataFrame:
    rows = pd.read_csv(
        path,
        sep="\t",
        dtype={"sample_id": str, "tweet_id": str, "image_id": str},
        keep_default_na=False,
    )
    required = {
        "sample_id",
        "event_name",
        "tweet_id",
        "image_id",
        "tweet_text",
        "image_relpath",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise FeatureIntegrityError(f"Manifest columns missing: {missing}")
    if rows[list(required)].astype(str).eq("").any().any():
        raise FeatureIntegrityError("Required manifest fields contain empty values")
    if rows["sample_id"].duplicated().any() or rows["image_id"].duplicated().any():
        raise FeatureIntegrityError("sample_id and image_id must be unique")
    if expected_rows >= 0 and len(rows) != expected_rows:
        raise FeatureIntegrityError(
            f"Manifest row count differs: {len(rows)} != {expected_rows}"
        )
    return rows.reset_index(drop=True)


def _batches(values: list[str], size: int) -> Iterable[list[str]]:
    if size <= 0:
        raise ValueError("Batch sizes must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _pooled_features(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooled = getattr(output, "pooler_output", None)
    if not isinstance(pooled, torch.Tensor):
        raise TypeError(f"Unsupported CLIP feature output: {type(output)!r}")
    return pooled


def _resolve_image(image_root: Path, relative: str) -> Path:
    normalized = str(relative).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or ".." in parts or Path(normalized).is_absolute():
        raise ValueError(f"Invalid relative image path: {relative!r}")
    path = image_root.joinpath(*parts)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _extract_text(
    rows: pd.DataFrame,
    model: CLIPModel,
    processor: CLIPProcessor,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for batch in _batches(rows["tweet_text"].astype(str).tolist(), batch_size):
        inputs = processor(
            text=batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            features = _pooled_features(model.get_text_features(**inputs))
            features = F.normalize(features.float(), p=2, dim=-1)
        outputs.append(features.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(outputs, axis=0)


def _extract_images(
    rows: pd.DataFrame,
    image_root: Path,
    model: CLIPModel,
    processor: CLIPProcessor,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    paths = rows["image_relpath"].astype(str).tolist()
    if batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    for start in range(0, len(paths), batch_size):
        images: list[Image.Image] = []
        try:
            for relative in paths[start : start + batch_size]:
                with Image.open(_resolve_image(image_root, relative)) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt")
            inputs = {name: value.to(device) for name, value in inputs.items()}
            with torch.inference_mode(), torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                features = _pooled_features(model.get_image_features(**inputs))
                features = F.normalize(features.float(), p=2, dim=-1)
            outputs.append(features.cpu().numpy().astype(np.float32, copy=False))
        finally:
            for image in images:
                image.close()
    return np.concatenate(outputs, axis=0)


def _validate_features(value: np.ndarray, name: str, row_count: int) -> None:
    expected_shape = (row_count, FEATURE_DIMENSION)
    if value.shape != expected_shape:
        raise FeatureIntegrityError(
            f"{name} feature shape differs: {value.shape} != {expected_shape}"
        )
    if value.dtype != np.float32 or not np.isfinite(value).all():
        raise FeatureIntegrityError(f"{name} features must be finite FP32 values")
    norms = np.linalg.norm(value, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-4, rtol=0.0):
        raise FeatureIntegrityError(f"{name} features are not unit normalized")


def _load_clip(args: argparse.Namespace) -> tuple[CLIPModel, CLIPProcessor]:
    if args.model_path is not None:
        if not args.model_path.is_dir():
            raise FileNotFoundError(f"Local model directory not found: {args.model_path}")
        source = str(args.model_path)
        revision = None
        local_only = True
    else:
        source = MODEL_ID
        revision = MODEL_REVISION
        local_only = bool(args.local_files_only)
    common = {
        "revision": revision,
        "cache_dir": args.cache_dir,
        "local_files_only": local_only,
    }
    processor = CLIPProcessor.from_pretrained(source, use_fast=False, **common)
    model = CLIPModel.from_pretrained(source, **common)
    return model, processor


def main() -> None:
    args = parse_args()
    rows = _load_manifest(args.manifest, args.expected_rows)
    if not args.image_root.is_dir():
        raise FileNotFoundError(f"Image root not found: {args.image_root}")
    output_paths = [
        args.output_dir / "index.csv",
        args.output_dir / "text_features.npy",
        args.output_dir / "image_features.npy",
    ]
    existing = [str(p) for p in output_paths if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing outputs: {existing}; pass --overwrite"
        )

    device = torch.device(args.device)
    model, processor = _load_clip(args)
    model.eval().requires_grad_(False).to(device)
    text = _extract_text(
        rows, model, processor, batch_size=args.text_batch_size, device=device
    )
    image = _extract_images(
        rows,
        args.image_root,
        model,
        processor,
        batch_size=args.image_batch_size,
        device=device,
    )
    _validate_features(text, "Text", len(rows))
    _validate_features(image, "Image", len(rows))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows[["sample_id", "event_name", "tweet_id", "image_id", "image_relpath"]].to_csv(
        output_paths[0], index=False, encoding="utf-8"
    )
    np.save(output_paths[1], text, allow_pickle=False)
    np.save(output_paths[2], image, allow_pickle=False)
    print(
        json.dumps(
            {
                "status": "complete",
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "rows": len(rows),
                "dimension": FEATURE_DIMENSION,
                "dtype": "float32",
                "per_sample_l2_normalized": True,
                "output_dir": str(args.output_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
