#!/usr/bin/env python3
"""Run the primary frozen-CLIP CrisisMMD experiment (select, predict, score, or all).

Subcommands:
- ``select``: Six-fold source-event OOF checkpoint selection at seed 13.
- ``predict``: Refit all six prediction heads across 7 outer folds x 3 seeds and
  save label-blind ``.npz`` probability artifacts.
- ``score``: Join predictions to native labels, compute minimum-KL projection
  controls ``Q_M`` and ``Q_{M,tau}``, and write the seven aggregate score JSONs.
- ``all``: Run (optional ``--reselect``) -> ``predict`` -> ``score``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisis_pair.experiment import (  # noqa: E402
    configured_device,
    load_experiment_config,
    load_selected_epochs,
    load_task_data,
    prediction_path,
    refit_outer_cell,
    select_source_cell,
    selected_epoch_map_from_run,
    write_prediction_cell,
)
from crisis_pair.scoring import (  # noqa: E402
    AGREEMENT_ARTIFACT_KEY,
    ARTIFACT_TO_METHOD,
    EVENT_ORDER,
    SCORE_FILE_SCHEMAS,
    SEED_ORDER,
    TASK_ORDER,
    ScoringError,
    build_score_registry,
    score_cell,
    write_score_bundle,
)

ARRAY_ALIASES = {
    "q0": ("q0",),
    "cross": ("cross", "cross_conditioned_natural_erm"),
    "direct": ("direct", "direct_joint_natural_erm"),
    "rank8": ("rank8", "anchored_rank8_natural_erm"),
    "groupdro": ("groupdro", "direct_joint_event_relation_groupdro"),
    AGREEMENT_ARTIFACT_KEY: (
        AGREEMENT_ARTIFACT_KEY,
        "agreement",
        "agreed_fusion_natural_erm",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "crisismmd.json",
        help="Path to the CrisisMMD configuration JSON.",
    )
    common.add_argument(
        "--manifest-dir",
        type=Path,
        default=REPO_ROOT / "prepared",
        help="Directory containing manifest_informative.tsv and manifest_humanitarian5.tsv.",
    )

    p_sel = sub.add_parser("select", parents=[common], help="Run 6-fold source-only OOF selection.")
    p_sel.add_argument("--feature-dir", type=Path, default=REPO_ROOT / "features")
    p_sel.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs" / "frozen_clip" / "source_selection.json",
    )
    p_sel.add_argument("--device", choices=("auto", "cpu", "cuda"))
    p_sel.add_argument(
        "--verify-reported",
        action="store_true",
        help="Raise an error if selected epochs differ from Table S4 in configs/crisismmd.json.",
    )

    p_pred = sub.add_parser("predict", parents=[common], help="Refit outer folds and write .npz predictions.")
    p_pred.add_argument("--feature-dir", type=Path, default=REPO_ROOT / "features")
    p_pred.add_argument(
        "--selected-epochs",
        type=Path,
        help="Optional selection JSON; defaults to reported epochs in --config.",
    )
    p_pred.add_argument(
        "--predictions-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "frozen_clip" / "predictions",
    )
    p_pred.add_argument("--device", choices=("auto", "cpu", "cuda"))
    p_pred.add_argument("--overwrite", action="store_true")

    p_score = sub.add_parser("score", parents=[common], help="Score outer predictions and compute KL projections.")
    p_score.add_argument(
        "--predictions-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "frozen_clip" / "predictions",
    )
    p_score.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "frozen_clip" / "scores",
    )
    p_score.add_argument("--overwrite", action="store_true")

    p_all = sub.add_parser("all", parents=[common], help="Run (optional --reselect) -> predict -> score.")
    p_all.add_argument("--feature-dir", type=Path, default=REPO_ROOT / "features")
    p_all.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "frozen_clip",
    )
    p_all.add_argument("--reselect", action="store_true", help="Re-run source selection instead of using reported epochs.")
    p_all.add_argument("--device", choices=("auto", "cpu", "cuda"))
    p_all.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


def _run_select(
    config: dict[str, Any],
    *,
    config_path: Path,
    manifest_dir: Path,
    feature_dir: Path,
    output_path: Path,
    device_override: str | None,
    verify_reported: bool,
) -> Path:
    device = configured_device(config, device_override)
    reported = load_selected_epochs(config_path)
    result: dict[str, Any] = {
        "schema_version": 1,
        "selection_seed": int(config["selection"]["seed"]),
        "nll_tie": float(config["selection"]["nll_tie"]),
        "rank8_gate": float(config["selection"]["rank8_gate"]),
        "tasks": {},
    }
    for task in config["tasks"]:
        print(f"[select] loading {task} on {device}", flush=True)
        data = load_task_data(
            config, task, manifest_dir=manifest_dir, feature_dir=feature_dir, device=device
        )
        result["tasks"][task] = {}
        for outer_event in config["events"]:
            print(f"[select] {task}/{outer_event}", flush=True)
            result["tasks"][task][outer_event] = select_source_cell(
                config, data, outer_event
            )
    selected = selected_epoch_map_from_run(result)
    matches = selected["tasks"] == reported["tasks"]
    result["matches_reported_epochs"] = matches
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[select] wrote {output_path} (matches Table S4: {matches})", flush=True)
    if verify_reported and not matches:
        raise SystemExit("Selected epochs differ from reported epochs in configs/crisismmd.json")
    return output_path


def _run_predict(
    config: dict[str, Any],
    *,
    selected_epochs_path: Path,
    manifest_dir: Path,
    feature_dir: Path,
    predictions_dir: Path,
    device_override: str | None,
    overwrite: bool,
) -> None:
    selected_epochs = load_selected_epochs(selected_epochs_path)
    device = configured_device(config, device_override)
    for task in config["tasks"]:
        print(f"[predict] loading {task} on {device}", flush=True)
        data = load_task_data(
            config, task, manifest_dir=manifest_dir, feature_dir=feature_dir, device=device
        )
        for outer_event in config["events"]:
            for seed in config["outer"]["seeds"]:
                path = prediction_path(predictions_dir, task, outer_event, int(seed))
                if path.exists() and not overwrite:
                    print(f"[predict] skipping existing {path}", flush=True)
                    continue
                print(f"[predict] fitting {task}/{outer_event}/seed_{seed}", flush=True)
                sample_ids, predictions = refit_outer_cell(
                    config, selected_epochs, data, outer_event, int(seed)
                )
                write_prediction_cell(path, sample_ids, predictions)
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def _read_manifest_for_scoring(path: Path, task: str) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise ScoringError(f"Missing prepared manifest: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"sample_id", "event_name", "label_text_id", "label_image_id"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ScoringError(f"{path} must contain columns {sorted(required)}")
        result: dict[str, dict[str, str]] = {}
        for row in reader:
            sid = str(row["sample_id"]).strip()
            if not sid or sid in result:
                raise ScoringError(f"Duplicate or empty sample_id in {path}")
            if row.get("task") and row["task"].strip() != task:
                raise ScoringError(f"Task column mismatch in {path}")
            result[sid] = {
                "event_name": str(row["event_name"]).strip(),
                "label_text_id": str(int(row["label_text_id"])),
                "label_image_id": str(int(row["label_image_id"])),
            }
    return result


def _load_prediction_npz(path: Path) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    if not path.is_file():
        raise ScoringError(f"Missing prediction artifact: {path}")
    with np.load(path, allow_pickle=False) as npz:
        sample_key = "sample_ids" if "sample_ids" in npz.files else "sample_id"
        raw_ids = np.asarray(npz[sample_key]).tolist()
        sample_ids = tuple(
            x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids
        )
        arrays: dict[str, np.ndarray] = {}
        for key in (*ARTIFACT_TO_METHOD, AGREEMENT_ARTIFACT_KEY):
            matches = [alias for alias in ARRAY_ALIASES[key] if alias in npz.files]
            if len(matches) != 1:
                raise ScoringError(f"{path}: expected one of {ARRAY_ALIASES[key]}")
            arrays[key] = np.array(npz[matches[0]], copy=True)
    return sample_ids, arrays


def _run_score(
    *,
    manifest_dir: Path,
    predictions_dir: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    existing = [output_dir / name for name in SCORE_FILE_SCHEMAS if (output_dir / name).exists()]
    if existing and not overwrite:
        raise ScoringError(
            f"Output score files already exist in {output_dir}; pass --overwrite"
        )
    manifests = {
        task: _read_manifest_for_scoring(manifest_dir / f"manifest_{task}.tsv", task)
        for task in TASK_ORDER
    }
    cell_metrics = []
    projection_reports = []
    populations: dict[tuple[str, str], dict[str, Any]] = {}
    total = len(TASK_ORDER) * len(SEED_ORDER) * len(EVENT_ORDER)
    done = 0
    for task in TASK_ORDER:
        for seed in SEED_ORDER:
            for event in EVENT_ORDER:
                path = predictions_dir / task / event / f"seed_{seed}.npz"
                sample_ids, arrays = _load_prediction_npz(path)
                expected_ids = {
                    sid for sid, r in manifests[task].items() if r["event_name"] == event
                }
                if set(sample_ids) != expected_ids:
                    raise ScoringError(f"Sample ID set mismatch in {path}")
                yt = np.array([int(manifests[task][sid]["label_text_id"]) for sid in sample_ids], dtype=np.int64)
                yv = np.array([int(manifests[task][sid]["label_image_id"]) for sid in sample_ids], dtype=np.int64)
                metrics, population, projection = score_cell(
                    task=task,
                    outer_event=event,
                    seed=seed,
                    probabilities=arrays,
                    y_text=yt,
                    y_image=yv,
                )
                cell_metrics.append(metrics)
                projection_reports.append(projection)
                populations[(task, event)] = population
                done += 1
                print(f"[score] [{done:02d}/{total}] {task}/{event}/seed_{seed}", flush=True)

    registry = build_score_registry(
        cell_metrics,
        [populations[(t, e)] for t in TASK_ORDER for e in EVENT_ORDER],
        projection_reports,
    )
    written = write_score_bundle(registry, output_dir)
    print(f"[score] wrote {len(written)} aggregate files to {output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    if args.command == "select":
        _run_select(
            config,
            config_path=args.config,
            manifest_dir=args.manifest_dir,
            feature_dir=args.feature_dir,
            output_path=args.output,
            device_override=args.device,
            verify_reported=args.verify_reported,
        )
    elif args.command == "predict":
        _run_predict(
            config,
            selected_epochs_path=args.selected_epochs or args.config,
            manifest_dir=args.manifest_dir,
            feature_dir=args.feature_dir,
            predictions_dir=args.predictions_dir,
            device_override=args.device,
            overwrite=args.overwrite,
        )
    elif args.command == "score":
        _run_score(
            manifest_dir=args.manifest_dir,
            predictions_dir=args.predictions_dir,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
    elif args.command == "all":
        epochs_source = args.config
        if args.reselect:
            epochs_source = _run_select(
                config,
                config_path=args.config,
                manifest_dir=args.manifest_dir,
                feature_dir=args.feature_dir,
                output_path=args.work_dir / "source_selection.json",
                device_override=args.device,
                verify_reported=False,
            )
        pred_dir = args.work_dir / "predictions"
        _run_predict(
            config,
            selected_epochs_path=epochs_source,
            manifest_dir=args.manifest_dir,
            feature_dir=args.feature_dir,
            predictions_dir=pred_dir,
            device_override=args.device,
            overwrite=args.overwrite,
        )
        _run_score(
            manifest_dir=args.manifest_dir,
            predictions_dir=pred_dir,
            output_dir=args.work_dir / "scores",
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
