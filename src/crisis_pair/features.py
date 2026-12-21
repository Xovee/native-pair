"""Validated alignment between prepared manifests and frozen CLIP caches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class FeatureIntegrityError(ValueError):
    """Raised when a frozen feature cache violates its public contract."""


@dataclass(frozen=True)
class FrozenFeatureTable:
    manifest: pd.DataFrame
    text: np.ndarray
    image: np.ndarray

    def __post_init__(self) -> None:
        row_count = len(self.manifest)
        if self.text.ndim != 2 or self.image.ndim != 2:
            raise FeatureIntegrityError("Feature matrices must be two-dimensional")
        if len(self.text) != row_count or len(self.image) != row_count:
            raise FeatureIntegrityError("Feature and manifest row counts differ")
        if self.text.shape[1] != self.image.shape[1]:
            raise FeatureIntegrityError("Text and image feature dimensions differ")
        if self.text.dtype != np.float32 or self.image.dtype != np.float32:
            raise FeatureIntegrityError("Frozen features must be FP32")
        if not np.isfinite(self.text).all() or not np.isfinite(self.image).all():
            raise FeatureIntegrityError("Frozen features contain non-finite values")

    @property
    def dimension(self) -> int:
        return int(self.text.shape[1])

    @property
    def label_count(self) -> int:
        required = {"label_text_id", "label_image_id"}
        if not required.issubset(self.manifest.columns):
            raise FeatureIntegrityError("Manifest does not contain mapped label IDs")
        return max(
            int(self.manifest["label_text_id"].max()),
            int(self.manifest["label_image_id"].max()),
        ) + 1

    def positions(self, frame: pd.DataFrame) -> np.ndarray:
        """Return feature positions for a manifest-derived partition."""

        if "sample_id" not in frame:
            raise FeatureIntegrityError("Partition has no sample_id")
        position_by_id = pd.Series(
            np.arange(len(self.manifest), dtype=np.int64),
            index=self.manifest["sample_id"].astype(str),
        )
        positions = position_by_id.reindex(frame["sample_id"].astype(str))
        if positions.isna().any():
            missing = frame.loc[
                positions.isna().to_numpy(), "sample_id"
            ].head(5).tolist()
            raise FeatureIntegrityError(
                f"Partition IDs are absent from the feature table: {missing}"
            )
        return positions.to_numpy(dtype=np.int64)


def _check_unit_norm(features: np.ndarray, name: str) -> None:
    norms = np.linalg.norm(features, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-4, rtol=0.0):
        raise FeatureIntegrityError(
            f"{name} features are not per-sample L2 normalized; "
            f"range=({norms.min():.6f}, {norms.max():.6f})"
        )


def load_frozen_feature_table(
    manifest_path: str | Path,
    feature_dir: str | Path,
    *,
    expected_dimension: int = 768,
) -> FrozenFeatureTable:
    """Join a task manifest to the shared cache by sample and image IDs."""

    manifest = pd.read_csv(
        Path(manifest_path),
        sep="\t",
        dtype={"sample_id": str, "tweet_id": str, "image_id": str},
        keep_default_na=False,
    )
    root = Path(feature_dir)
    index = pd.read_csv(
        root / "index.csv",
        dtype={"sample_id": str, "tweet_id": str, "image_id": str},
        keep_default_na=False,
    )
    required_index = {
        "sample_id",
        "event_name",
        "tweet_id",
        "image_id",
        "image_relpath",
    }
    missing = sorted(required_index.difference(index.columns))
    if missing:
        raise FeatureIntegrityError(f"Feature index columns missing: {missing}")
    keys = ["sample_id", "image_id"]
    if index.duplicated(keys).any() or manifest.duplicated(keys).any():
        raise FeatureIntegrityError("sample_id/image_id keys must be unique")

    text_cache = np.load(
        root / "text_features.npy", mmap_mode="r", allow_pickle=False
    )
    image_cache = np.load(
        root / "image_features.npy", mmap_mode="r", allow_pickle=False
    )
    expected_shape = (len(index), int(expected_dimension))
    if text_cache.shape != expected_shape or image_cache.shape != expected_shape:
        raise FeatureIntegrityError(
            "Feature cache shape differs from the index/dimension contract: "
            f"text={text_cache.shape}, image={image_cache.shape}, "
            f"expected={expected_shape}"
        )
    if text_cache.dtype != np.float32 or image_cache.dtype != np.float32:
        raise FeatureIntegrityError("Feature cache arrays must be stored as FP32")

    indexed = index.copy()
    indexed["feature_row"] = np.arange(len(indexed), dtype=np.int64)
    joined = manifest.merge(
        indexed[
            keys + ["event_name", "tweet_id", "image_relpath", "feature_row"]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
        suffixes=("", "_feature"),
        sort=False,
    )
    if joined["feature_row"].isna().any():
        examples = joined.loc[
            joined["feature_row"].isna(), "sample_id"
        ].head(5).tolist()
        raise FeatureIntegrityError(f"Manifest rows missing from cache: {examples}")
    for column in ("event_name", "tweet_id", "image_relpath"):
        mismatch = joined[column].astype(str).ne(
            joined[f"{column}_feature"].astype(str)
        )
        if mismatch.any():
            examples = joined.loc[mismatch, "sample_id"].head(5).tolist()
            raise FeatureIntegrityError(
                f"Feature index {column} mismatch for samples: {examples}"
            )

    order = joined["feature_row"].to_numpy(dtype=np.int64)
    text = np.asarray(text_cache[order], dtype=np.float32)
    image = np.asarray(image_cache[order], dtype=np.float32)
    _check_unit_norm(text, "Text")
    _check_unit_norm(image, "Image")
    clean_manifest = joined.drop(
        columns=[
            "feature_row",
            "event_name_feature",
            "tweet_id_feature",
            "image_relpath_feature",
        ]
    ).reset_index(drop=True)
    return FrozenFeatureTable(manifest=clean_manifest, text=text, image=image)


__all__ = [
    "FeatureIntegrityError",
    "FrozenFeatureTable",
    "load_frozen_feature_table",
]
