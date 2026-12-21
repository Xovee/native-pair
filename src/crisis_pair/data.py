"""Portable CrisisMMD v2.0 loading and label mapping.

The released scalar ``label`` is intentionally never copied into a prepared
manifest. On a native text/image disagreement it is not an independently
adjudicated post label. Text normalization is used only to identify exact
cross-event duplicate content; CLIP receives the released tweet text.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd


class DataIntegrityError(ValueError):
    """Raised when the supplied dataset violates the documented contract."""


_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_USER_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
_SPACE_RE = re.compile(r"\s+")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate the portable data configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("schema_version") != 1:
        raise DataIntegrityError("Unsupported or missing data config schema_version")
    if not isinstance(config.get("dataset"), Mapping):
        raise DataIntegrityError("Data config must define a dataset object")
    if not isinstance(config.get("tasks"), Mapping) or not config["tasks"]:
        raise DataIntegrityError("Data config must define at least one task")
    return config


def normalize_tweet_text(text: str) -> str:
    """Return the fixed duplicate-detection normalization of a tweet."""

    value = unicodedata.normalize("NFKC", html.unescape(str(text))).casefold()
    value = _URL_RE.sub("<url>", value)
    value = _USER_RE.sub("<user>", value)
    return _SPACE_RE.sub(" ", value).strip()


def text_fingerprint(text: str) -> str:
    """Hash normalized text without storing another text representation."""

    normalized = normalize_tweet_text(text).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def _require_columns(
    frame: pd.DataFrame, required: Sequence[str], source: Path
) -> None:
    missing = sorted(set(map(str, required)).difference(frame.columns))
    if missing:
        raise DataIntegrityError(f"{source} is missing required columns: {missing}")


def _read_official_splits(
    *,
    annotation_dir: Path,
    file_stem: str,
    official_splits: Sequence[str],
    required_columns: Sequence[str],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split in official_splits:
        source = annotation_dir / f"{file_stem}_{split}.tsv"
        if not source.is_file():
            raise DataIntegrityError(f"Missing CrisisMMD annotation file: {source}")
        frame = pd.read_csv(
            source,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
        )
        _require_columns(frame, required_columns, source)
        frame = frame.copy()
        frame["official_split"] = str(split)
        frames.append(frame)
    return pd.concat(frames, axis=0, ignore_index=True)


def load_task_manifest(
    config: Mapping[str, Any],
    task_name: str,
    *,
    annotation_dir: str | Path,
) -> pd.DataFrame:
    """Concatenate the three released splits and map both modality labels."""

    tasks = config["tasks"]
    if task_name not in tasks:
        raise DataIntegrityError(f"Unknown task: {task_name}")
    task = tasks[task_name]
    dataset = config["dataset"]
    annotation_path = Path(annotation_dir)
    if not annotation_path.is_dir():
        raise DataIntegrityError(
            f"CrisisMMD annotation directory does not exist: {annotation_path}"
        )

    raw = _read_official_splits(
        annotation_dir=annotation_path,
        file_stem=str(task["source_file_stem"]),
        official_splits=tuple(map(str, dataset["official_splits"])),
        required_columns=tuple(map(str, dataset["required_columns"])),
    )
    critical = (
        "event_name",
        "tweet_id",
        "image_id",
        "tweet_text",
        "image",
        "label_text",
        "label_image",
    )
    empty = {name: int(raw[name].eq("").sum()) for name in critical}
    empty = {name: count for name, count in empty.items() if count}
    if empty:
        raise DataIntegrityError(f"Empty required annotation values: {empty}")

    expected_rows = int(dataset["expected_original_rows"])
    if len(raw) != expected_rows:
        raise DataIntegrityError(
            f"Row-count mismatch for {task_name}: {len(raw)} != {expected_rows}"
        )
    event_order = tuple(map(str, dataset["event_order"]))
    if set(raw["event_name"]) != set(event_order):
        raise DataIntegrityError(
            "Event mismatch: "
            f"expected={list(event_order)}, observed={sorted(raw['event_name'].unique())}"
        )
    if raw["image_id"].duplicated().any():
        examples = raw.loc[
            raw["image_id"].duplicated(keep=False), "image_id"
        ].head(5).tolist()
        raise DataIntegrityError(f"image_id must be unique; examples={examples}")

    native_agreement = raw["label_text"].eq(raw["label_image"])
    documented_agreement = raw["label_text_image"].str.casefold().eq("positive")
    if not native_agreement.equals(documented_agreement):
        mismatch_count = int((native_agreement != documented_agreement).sum())
        raise DataIntegrityError(
            "Released agreement indicator differs from the two native labels on "
            f"{mismatch_count} rows"
        )

    label_map = {str(key): str(value) for key, value in task["label_map"].items()}
    label_order = tuple(map(str, task["label_order"]))
    observed_labels = set(raw["label_text"]).union(raw["label_image"])
    unmapped = sorted(observed_labels.difference(label_map))
    if unmapped:
        raise DataIntegrityError(f"Unmapped labels for {task_name}: {unmapped}")
    if set(label_map.values()) != set(label_order):
        raise DataIntegrityError(f"label_map and label_order differ for {task_name}")
    label_to_id = {label: index for index, label in enumerate(label_order)}

    manifest = pd.DataFrame(
        {
            "task": task_name,
            # image_id is unique in CrisisMMD and is shared by both task views.
            "sample_id": raw["image_id"],
            "event_name": raw["event_name"],
            "tweet_id": raw["tweet_id"],
            "tweet_group_id": raw["tweet_id"],
            "image_id": raw["image_id"],
            "tweet_text": raw["tweet_text"],
            "text_hash": raw["tweet_text"].map(text_fingerprint),
            "image_relpath": raw["image"],
            "official_split": raw["official_split"],
            "label_text_raw": raw["label_text"],
            "label_image_raw": raw["label_image"],
            "label_text": raw["label_text"].map(label_map),
            "label_image": raw["label_image"].map(label_map),
        }
    )
    manifest["label_text_id"] = manifest["label_text"].map(label_to_id).astype(int)
    manifest["label_image_id"] = manifest["label_image"].map(label_to_id).astype(int)
    manifest["pair_id"] = (
        manifest["label_text_id"] * len(label_order) + manifest["label_image_id"]
    )
    manifest["agreement"] = manifest["label_text_id"].eq(
        manifest["label_image_id"]
    )
    disagreements = int((~manifest["agreement"]).sum())
    expected_disagreements = int(task["expected_original_disagreements"])
    if disagreements != expected_disagreements:
        raise DataIntegrityError(
            f"Disagreement-count mismatch for {task_name}: "
            f"{disagreements} != {expected_disagreements}"
        )
    if manifest["sample_id"].duplicated().any():
        raise DataIntegrityError("sample_id must be unique")

    return manifest.sort_values(
        ["event_name", "tweet_id", "image_id"], kind="stable"
    ).reset_index(drop=True)


def assert_shared_task_identities(manifests: Mapping[str, pd.DataFrame]) -> None:
    """Verify that task views have exactly the same posts in the same order."""

    names = tuple(manifests)
    if not names:
        raise DataIntegrityError("No task manifests were supplied")
    identity_columns = (
        "sample_id",
        "event_name",
        "tweet_id",
        "tweet_group_id",
        "image_id",
        "tweet_text",
        "text_hash",
        "image_relpath",
    )
    reference = manifests[names[0]].loc[:, identity_columns].reset_index(drop=True)
    for name in names[1:]:
        candidate = manifests[name].loc[:, identity_columns].reset_index(drop=True)
        if not reference.equals(candidate):
            raise DataIntegrityError(
                f"Task {name} does not have the same ordered CrisisMMD identities "
                f"as task {names[0]}"
            )


__all__ = [
    "DataIntegrityError",
    "assert_shared_task_identities",
    "load_config",
    "load_task_manifest",
    "normalize_tweet_text",
    "text_fingerprint",
]
