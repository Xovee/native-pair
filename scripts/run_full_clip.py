#!/usr/bin/env python3
"""Run End-to-End CLIP ViT-L/14 fine-tuning on CrisisMMD Humanitarian-5.

Subcommands:
- ``prepare``: Build a verified uint8 224x224 crop and 77-token cache.
- ``select``: Select ``(lr, epoch)`` per fold on rotated source event ``(i+1) mod 7``.
- ``outer``: Refit all 42 outer cells (7 events x 3 seeds x {q0, direct}).
- ``score``: Score outer predictions and compute 20,000-draw paired event bootstrap CIs.
- ``all``: Run ``prepare`` -> (optional ``--reselect``) -> ``outer`` -> ``score``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisis_pair.full_clip import (  # noqa: E402
    PreprocessedClipCache,
    load_humanitarian_manifest,
    preprocess_clip_cache,
    run_full_clip_outer_folds,
    score_full_clip_predictions,
    select_full_clip_hyperparameters,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "full_clip.json",
    )
    common.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "prepared" / "manifest_humanitarian5.tsv",
        help="Prepared Humanitarian-5 manifest TSV.",
    )
    common.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "full_clip",
        help="Working directory for caches, selection records, predictions, and scores.",
    )

    model_opts = argparse.ArgumentParser(add_help=False)
    model_opts.add_argument("--model-path", type=Path, help="Optional local CLIP snapshot directory.")
    model_opts.add_argument("--cache-dir", type=Path, help="Optional Hugging Face cache directory.")
    model_opts.add_argument("--local-files-only", action="store_true")
    model_opts.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    p_prep = sub.add_parser("prepare", parents=[common, model_opts], help="Build uint8 image/token cache.")
    p_prep.add_argument("--image-root", type=Path, required=True, help="CrisisMMD root containing data_image/.")

    sub.add_parser("select", parents=[common, model_opts], help="Run source-event (lr, epoch) selection.")

    p_outer = sub.add_parser("outer", parents=[common, model_opts], help="Refit 42 outer cells.")
    p_outer.add_argument(
        "--selection",
        type=Path,
        help="Optional selection.json; defaults to work-dir/selection.json if present, else reported hyperparameters in --config.",
    )
    p_outer.add_argument("--save-checkpoints", action="store_true")
    p_outer.add_argument("--overwrite", action="store_true")

    sub.add_parser("score", parents=[common], help="Score 42 outer cells and run paired event bootstrap.")

    p_all = sub.add_parser("all", parents=[common, model_opts], help="Run prepare -> outer -> score.")
    p_all.add_argument("--image-root", type=Path, required=True, help="CrisisMMD root containing data_image/.")
    p_all.add_argument("--reselect", action="store_true", help="Re-run source selection instead of using reported hyperparameters.")
    p_all.add_argument("--save-checkpoints", action="store_true")
    p_all.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


def _resolve_selected(config: dict, work_dir: Path, override: Path | None) -> dict:
    if override is not None:
        raw = json.loads(override.read_text(encoding="utf-8"))
        return {
            ev: {m: rec["chosen"] for m, rec in methods.items()}
            for ev, methods in raw["selected"].items()
        }
    auto_path = work_dir / "selection.json"
    if auto_path.is_file():
        raw = json.loads(auto_path.read_text(encoding="utf-8"))
        return {
            ev: {m: rec["chosen"] for m, rec in methods.items()}
            for ev, methods in raw["selected"].items()
        }
    return config["selected_hyperparameters"]


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = load_humanitarian_manifest(args.manifest, config["events"])
    cache_dir = args.work_dir / "cache"

    if args.command == "prepare":
        report = preprocess_clip_cache(
            manifest,
            image_root=args.image_root,
            cache_dir=cache_dir,
            model_id=config["backbone"],
            revision=config["pretrained_revision"],
            model_path=args.model_path,
            hf_cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "select":
        device = torch.device(args.device)
        cache = PreprocessedClipCache(cache_dir, device)
        select_full_clip_hyperparameters(
            cache,
            manifest,
            config=config,
            output_dir=args.work_dir,
            device=device,
            model_path=args.model_path,
            hf_cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    elif args.command == "outer":
        device = torch.device(args.device)
        cache = PreprocessedClipCache(cache_dir, device)
        selected = _resolve_selected(config, args.work_dir, args.selection)
        run_full_clip_outer_folds(
            cache,
            manifest,
            config=config,
            selected_hyperparameters=selected,
            output_dir=args.work_dir,
            device=device,
            save_checkpoints=args.save_checkpoints,
            overwrite=args.overwrite,
            model_path=args.model_path,
            hf_cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    elif args.command == "score":
        report = score_full_clip_predictions(
            manifest,
            config=config,
            prediction_dir=args.work_dir / "predictions",
            output_path=args.work_dir / "scores.json",
        )
        print(json.dumps(report["equal_event_seed_averaged"], indent=2))
    elif args.command == "all":
        device = torch.device(args.device)
        if not (cache_dir / "cache_info.json").is_file() or args.overwrite:
            preprocess_clip_cache(
                manifest,
                image_root=args.image_root,
                cache_dir=cache_dir,
                model_id=config["backbone"],
                revision=config["pretrained_revision"],
                model_path=args.model_path,
                hf_cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )
        cache = PreprocessedClipCache(cache_dir, device)
        if args.reselect:
            sel_out = select_full_clip_hyperparameters(
                cache,
                manifest,
                config=config,
                output_dir=args.work_dir,
                device=device,
                model_path=args.model_path,
                hf_cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )
            selected = {
                ev: {m: rec["chosen"] for m, rec in methods.items()}
                for ev, methods in sel_out["selected"].items()
            }
        else:
            selected = config["selected_hyperparameters"]
        run_full_clip_outer_folds(
            cache,
            manifest,
            config=config,
            selected_hyperparameters=selected,
            output_dir=args.work_dir,
            device=device,
            save_checkpoints=args.save_checkpoints,
            overwrite=args.overwrite,
            model_path=args.model_path,
            hf_cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        report = score_full_clip_predictions(
            manifest,
            config=config,
            prediction_dir=args.work_dir / "predictions",
            output_path=args.work_dir / "scores.json",
        )
        print(json.dumps(report["equal_event_seed_averaged"], indent=2))


if __name__ == "__main__":
    main()
