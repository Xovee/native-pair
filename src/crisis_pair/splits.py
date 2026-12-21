"""Global duplicate quarantine and event-disjoint split plans."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd


class SplitIntegrityError(ValueError):
    """Raised when a quarantine or event partition violates the protocol."""


DEFAULT_LEAKAGE_KEYS = (
    "sample_id",
    "image_id",
    "tweet_group_id",
    "text_hash",
    "image_sha256",
)
DEFAULT_QUARANTINE_KEYS = ("text_hash", "image_sha256")


def stable_digest(values: Iterable[object]) -> str:
    payload = "\n".join(sorted(map(str, values))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def manifest_digest(manifest: pd.DataFrame) -> str:
    """Fingerprint identities, labels, and exact-image hashes."""

    columns = (
        "sample_id",
        "event_name",
        "text_hash",
        "image_sha256",
        "label_text_id",
        "label_image_id",
    )
    missing = sorted(set(columns).difference(manifest.columns))
    if missing:
        raise SplitIntegrityError(f"Manifest digest columns missing: {missing}")
    rows = manifest.loc[:, columns].astype(str).agg("\t".join, axis=1)
    return stable_digest(rows)


def assert_no_cross_event_duplicates(
    manifest: pd.DataFrame,
    *,
    quarantine_keys: Sequence[str] = DEFAULT_QUARANTINE_KEYS,
) -> None:
    for key in quarantine_keys:
        if key not in manifest:
            raise SplitIntegrityError(f"Quarantine key missing: {key}")
        if manifest[key].astype(str).eq("").any():
            raise SplitIntegrityError(f"Quarantine key contains empty values: {key}")
        event_counts = manifest.groupby(key, observed=True)["event_name"].nunique()
        if (event_counts > 1).any():
            raise SplitIntegrityError(f"Cross-event {key} cluster survived quarantine")


def globally_quarantine_duplicates(
    manifest: pd.DataFrame,
    *,
    quarantine_keys: Sequence[str] = DEFAULT_QUARANTINE_KEYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove every member of each duplicate cluster spanning events."""

    required = {"sample_id", "event_name", *map(str, quarantine_keys)}
    missing = sorted(required.difference(manifest.columns))
    if missing:
        raise SplitIntegrityError(f"Global-quarantine columns missing: {missing}")
    if manifest["sample_id"].duplicated().any():
        raise SplitIntegrityError("sample_id must be unique before quarantine")

    masks: dict[str, pd.Series] = {}
    excluded = pd.Series(False, index=manifest.index)
    for key in map(str, quarantine_keys):
        if manifest[key].astype(str).eq("").any():
            raise SplitIntegrityError(f"Quarantine key contains empty values: {key}")
        event_counts = manifest.groupby(key, observed=True)["event_name"].nunique()
        cross_event_values = set(event_counts[event_counts > 1].index.astype(str))
        masks[key] = manifest[key].astype(str).isin(cross_event_values)
        excluded |= masks[key]

    retained = manifest.loc[~excluded].copy().reset_index(drop=True)
    removed = manifest.loc[excluded].copy()
    if not removed.empty:
        removed["quarantine_reason"] = [
            ";".join(
                f"cross_event_{key}" for key in quarantine_keys if bool(masks[key].loc[i])
            )
            for i in removed.index
        ]
    removed = removed.reset_index(drop=True)
    if len(retained) + len(removed) != len(manifest):
        raise RuntimeError("Global quarantine did not partition the manifest")
    assert_no_cross_event_duplicates(retained, quarantine_keys=quarantine_keys)
    return retained, removed


def _partition_record(partitions: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    return {
        name: {
            "events": sorted(frame["event_name"].unique().tolist()),
            "rows": int(len(frame)),
            "sample_id_digest": stable_digest(frame["sample_id"]),
        }
        for name, frame in partitions.items()
    }


def _partition_retained_manifest(
    manifest: pd.DataFrame,
    *,
    target_event: str,
    validation_event: str | None = None,
    leakage_keys: Sequence[str] = DEFAULT_LEAKAGE_KEYS,
) -> dict[str, pd.DataFrame]:
    events = set(manifest["event_name"])
    if target_event not in events:
        raise SplitIntegrityError(f"Unknown target event: {target_event}")
    if validation_event is not None and (
        validation_event not in events or validation_event == target_event
    ):
        raise SplitIntegrityError("Validation event must be a distinct source event")

    target = manifest["event_name"].eq(target_event)
    empty = manifest.iloc[0:0].copy()
    if validation_event is None:
        partitions = {
            "train": manifest.loc[~target],
            "test": manifest.loc[target],
            "excluded": empty,
        }
    else:
        validation = manifest["event_name"].eq(validation_event)
        partitions = {
            "train": manifest.loc[~target & ~validation],
            "validation": manifest.loc[validation],
            "test": manifest.loc[target],
            "excluded": empty,
        }

    active = [name for name in partitions if name != "excluded"]
    all_ids = [
        sample_id
        for name in active
        for sample_id in partitions[name]["sample_id"].astype(str)
    ]
    if len(all_ids) != len(manifest) or len(set(all_ids)) != len(manifest):
        raise SplitIntegrityError("Partitions do not form an exact disjoint cover")
    for name in active:
        if partitions[name].empty:
            raise SplitIntegrityError(f"Partition is empty: {name}")
    for key in leakage_keys:
        if key not in manifest:
            raise SplitIntegrityError(f"Leakage key missing: {key}")
        for left_index, left_name in enumerate(active):
            left_values = set(partitions[left_name][key].astype(str))
            for right_name in active[left_index + 1 :]:
                overlap = left_values.intersection(
                    partitions[right_name][key].astype(str)
                )
                if overlap:
                    raise SplitIntegrityError(
                        f"{key} overlaps {left_name} and {right_name}; "
                        f"examples={sorted(overlap)[:3]}"
                    )
    return partitions


def build_split_plan(
    manifest: pd.DataFrame,
    *,
    task_name: str,
    event_order: Sequence[str],
    leakage_keys: Sequence[str] = DEFAULT_LEAKAGE_KEYS,
    quarantine_keys: Sequence[str] = DEFAULT_QUARANTINE_KEYS,
) -> dict[str, Any]:
    """Build seven outer folds and their 42 source-only validation folds."""

    events = tuple(map(str, event_order))
    if len(events) != 7 or len(set(events)) != 7:
        raise SplitIntegrityError("The event order must contain seven unique events")
    if set(manifest["event_name"]) != set(events):
        raise SplitIntegrityError(
            f"Manifest events differ from configured events for {task_name}"
        )
    if manifest["sample_id"].duplicated().any():
        raise SplitIntegrityError("sample_id must be unique")
    assert_no_cross_event_duplicates(manifest, quarantine_keys=quarantine_keys)

    outer_folds: list[dict[str, Any]] = []
    for target_event in events:
        final_partitions = _partition_retained_manifest(
            manifest,
            target_event=target_event,
            leakage_keys=leakage_keys,
        )
        inner_folds: list[dict[str, Any]] = []
        for validation_event in events:
            if validation_event == target_event:
                continue
            inner_partitions = _partition_retained_manifest(
                manifest,
                target_event=target_event,
                validation_event=validation_event,
                leakage_keys=leakage_keys,
            )
            inner_folds.append(
                {
                    "validation_event": validation_event,
                    "partitions": _partition_record(inner_partitions),
                }
            )
        outer_folds.append(
            {
                "target_event": target_event,
                "final_fit": _partition_record(final_partitions),
                "source_only_model_selection": inner_folds,
            }
        )

    return {
        "schema_version": 1,
        "task": task_name,
        "protocol": "seven-event leave-one-event-out",
        "model_selection": "leave-one-source-event-out within each outer fold",
        "duplicate_policy": (
            "all rows in cross-event normalized-text or exact-image clusters "
            "were removed globally before split construction"
        ),
        "quarantine_keys": list(quarantine_keys),
        "manifest_digest": manifest_digest(manifest),
        "rows": int(len(manifest)),
        "events": list(events),
        "event_counts": {
            event: int(manifest["event_name"].eq(event).sum()) for event in events
        },
        "outer_fold_count": len(outer_folds),
        "inner_fold_count": sum(
            len(fold["source_only_model_selection"]) for fold in outer_folds
        ),
        "outer_folds": outer_folds,
    }


__all__ = [
    "DEFAULT_LEAKAGE_KEYS",
    "DEFAULT_QUARANTINE_KEYS",
    "SplitIntegrityError",
    "assert_no_cross_event_duplicates",
    "build_split_plan",
    "globally_quarantine_duplicates",
    "manifest_digest",
    "stable_digest",
]
