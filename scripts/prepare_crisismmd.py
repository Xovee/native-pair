#!/usr/bin/env python3
"""Prepare duplicate-controlled CrisisMMD v2.0 manifests and event split plans."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisis_pair.data import (  # noqa: E402
    DataIntegrityError,
    assert_shared_task_identities,
    load_config,
    load_task_manifest,
)
from crisis_pair.splits import (  # noqa: E402
    build_split_plan,
    globally_quarantine_duplicates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "crisismmd.json",
        help="Path to the CrisisMMD configuration file.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Extracted CrisisMMD v2.0 root containing crisismmd_datasplit_all/ and data_image/.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        help="Optional override for the annotation directory beneath --dataset-root.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        help="Optional override for the root against which image paths are resolved.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "prepared",
        help="Directory where duplicate-controlled manifests and split plans are written.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _resolve_image(image_root: Path, relative: str) -> Path:
    normalized = str(relative).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or ".." in parts or Path(normalized).is_absolute():
        raise ValueError(f"Invalid relative image path: {relative!r}")
    path = image_root.joinpath(*parts)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit_one(record: tuple[str, str, str, str], image_root: Path) -> dict[str, Any]:
    event_name, tweet_id, image_id, relative = record
    result: dict[str, Any] = {
        "event_name": event_name,
        "tweet_id": tweet_id,
        "image_id": image_id,
        "image_sha256": "",
        "image_width": -1,
        "image_height": -1,
        "image_format": "",
        "error": "",
    }
    try:
        path = _resolve_image(image_root, relative)
        result["image_sha256"] = _sha256_file(path)
        with Image.open(path) as image:
            result["image_width"], result["image_height"] = image.size
            result["image_format"] = image.format or ""
            image.verify()
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def audit_images(manifest: pd.DataFrame, image_root: Path, workers: int) -> pd.DataFrame:
    if workers <= 0:
        raise ValueError("--workers must be positive")
    records = list(
        manifest[["event_name", "tweet_id", "image_id", "image_relpath"]].itertuples(
            index=False, name=None
        )
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda item: _audit_one(item, image_root), records))
    audit = pd.DataFrame(rows)
    failures = audit[audit["error"].ne("")]
    if not failures.empty:
        examples = failures[["image_id", "error"]].head(5).to_dict(orient="records")
        raise DataIntegrityError(
            f"{len(failures)} images failed byte hashing or decoding; examples={examples}"
        )
    if audit["image_id"].duplicated().any():
        raise DataIntegrityError("Image audit produced duplicate image_id values")
    return audit.drop(columns=["error"])


def _attach_image_audit(manifest: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    merged = manifest.merge(
        audit[["image_id", "image_sha256", "image_width", "image_height", "image_format"]],
        on="image_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if merged["image_sha256"].isna().any() or merged["image_sha256"].eq("").any():
        raise DataIntegrityError("Some manifest rows have no verified image hash")
    return merged


def _assert_expected_population(
    manifest: pd.DataFrame, dataset_config: dict[str, Any]
) -> dict[str, int]:
    expected_total = int(dataset_config["expected_retained_rows"])
    if len(manifest) != expected_total:
        raise DataIntegrityError(
            f"Retained population differs: {len(manifest)} != {expected_total}"
        )
    event_order = tuple(map(str, dataset_config["event_order"]))
    observed = {
        event: int(manifest["event_name"].eq(event).sum()) for event in event_order
    }
    expected = {
        str(event): int(count)
        for event, count in dataset_config["expected_retained_event_counts"].items()
    }
    if observed != expected:
        raise DataIntegrityError(
            f"Retained event counts differ: observed={observed}, expected={expected}"
        )
    return observed


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if not args.dataset_root.is_dir():
        raise DataIntegrityError(f"Dataset root does not exist: {args.dataset_root}")
    annotation_dir = args.annotations_dir or (
        args.dataset_root / str(config["dataset"]["annotation_subdir"])
    )
    image_root = args.image_root or args.dataset_root

    output_paths = [
        path
        for task in config["tasks"]
        for path in (
            args.output_dir / f"manifest_{task}.tsv",
            args.output_dir / f"split_plan_{task}.json",
        )
    ]
    existing = [str(p) for p in output_paths if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing outputs: {existing}; pass --overwrite"
        )

    manifests = {
        task_name: load_task_manifest(config, task_name, annotation_dir=annotation_dir)
        for task_name in config["tasks"]
    }
    assert_shared_task_identities(manifests)
    first_task = next(iter(manifests))
    audit = audit_images(manifests[first_task], image_root, args.workers)
    audited = {
        task: _attach_image_audit(manifest, audit) for task, manifest in manifests.items()
    }

    quarantine_keys = tuple(map(str, config["dataset"]["quarantine_keys"]))
    reference_retained, reference_removed = globally_quarantine_duplicates(
        audited[first_task], quarantine_keys=quarantine_keys
    )
    retained_ids = set(reference_retained["sample_id"].astype(str))
    removed_ids = set(reference_removed["sample_id"].astype(str))

    prepared: dict[str, pd.DataFrame] = {}
    for task, manifest in audited.items():
        retained, removed = globally_quarantine_duplicates(
            manifest, quarantine_keys=quarantine_keys
        )
        if set(retained["sample_id"].astype(str)) != retained_ids or set(
            removed["sample_id"].astype(str)
        ) != removed_ids:
            raise DataIntegrityError("Global quarantine differs between task views")
        prepared[task] = retained
    assert_shared_task_identities(prepared)
    event_counts = _assert_expected_population(prepared[first_task], config["dataset"])

    retained_disagreements: dict[str, int] = {}
    for task, manifest in prepared.items():
        observed = int((~manifest["agreement"]).sum())
        expected = int(config["tasks"][task]["expected_retained_disagreements"])
        if observed != expected:
            raise DataIntegrityError(
                f"Retained disagreement count differs for {task}: {observed} != {expected}"
            )
        retained_disagreements[task] = observed

    args.output_dir.mkdir(parents=True, exist_ok=True)
    event_order = tuple(map(str, config["dataset"]["event_order"]))
    task_summaries: dict[str, Any] = {}
    for task, manifest in prepared.items():
        manifest_path = args.output_dir / f"manifest_{task}.tsv"
        plan_path = args.output_dir / f"split_plan_{task}.json"
        manifest.to_csv(manifest_path, sep="\t", index=False, encoding="utf-8")
        plan = build_split_plan(
            manifest,
            task_name=task,
            event_order=event_order,
            quarantine_keys=quarantine_keys,
        )
        plan["label_order"] = list(map(str, config["tasks"][task]["label_order"]))
        plan_path.write_text(
            json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        task_summaries[task] = {
            "manifest": manifest_path.name,
            "split_plan": plan_path.name,
            "rows": int(len(manifest)),
            "mapped_disagreements": retained_disagreements[task],
        }

    print(
        json.dumps(
            {
                "status": "complete",
                "dataset": str(config["dataset"]["name"]),
                "original_rows": int(config["dataset"]["expected_original_rows"]),
                "globally_removed_rows": int(len(reference_removed)),
                "retained_rows": int(len(reference_retained)),
                "retained_event_counts": event_counts,
                "tasks": task_summaries,
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
