#!/usr/bin/env python3
"""Run the MVSA-Single native-pair sentiment evaluation.

Subcommands:
- ``prepare``: Verify ``MVSA_Single.zip``, decode GB18030 text, and build the
  64-bit DCT ``pHash <= 4`` duplicate-group-disjoint 60/20/20 split.
- ``extract``: Extract frozen L2-normalized CLIP ViT-L/14 features.
- ``train``: Select epochs on Val (or use reported epochs) and refit 3 seeds on Train+Val.
- ``score``: Score Test predictions and run 2,000-draw paired duplicate-group bootstrap.
- ``all``: Run ``prepare`` -> ``extract`` -> ``train`` -> ``score``.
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

from crisis_pair.mvsa import (  # noqa: E402
    extract_mvsa_clip_features,
    prepare_mvsa_archive,
    score_mvsa_predictions,
    train_and_predict_mvsa,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "mvsa_single.json",
    )
    common.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "mvsa_single",
        help="Working directory for prepared data, features, predictions, and scores.",
    )
    common.add_argument("--overwrite", action="store_true")

    p_prep = sub.add_parser("prepare", parents=[common], help="Verify archive and build group-disjoint split.")
    p_prep.add_argument("--archive", type=Path, required=True, help="Path to official MVSA_Single.zip.")

    p_ext = sub.add_parser("extract", parents=[common], help="Extract frozen CLIP ViT-L/14 features.")
    p_ext.add_argument("--model-path", type=Path, help="Optional local CLIP snapshot directory.")
    p_ext.add_argument("--cache-dir", type=Path, help="Optional Hugging Face cache directory.")
    p_ext.add_argument("--local-files-only", action="store_true")
    p_ext.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_ext.add_argument("--text-batch-size", type=int, default=256)
    p_ext.add_argument("--image-batch-size", type=int, default=96)

    p_train = sub.add_parser("train", parents=[common], help="Select epochs and refit 3 seeds on Train+Val.")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--use-reported-epochs", action="store_true", help="Use reported epochs (80/80) directly.")

    sub.add_parser("score", parents=[common], help="Score Test predictions and run paired group bootstrap.")

    p_all = sub.add_parser("all", parents=[common], help="Run prepare -> extract -> train -> score.")
    p_all.add_argument("--archive", type=Path, required=True, help="Path to official MVSA_Single.zip.")
    p_all.add_argument("--model-path", type=Path, help="Optional local CLIP snapshot directory.")
    p_all.add_argument("--cache-dir", type=Path, help="Optional Hugging Face cache directory.")
    p_all.add_argument("--local-files-only", action="store_true")
    p_all.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_all.add_argument("--use-reported-epochs", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))

    if args.command == "prepare":
        report = prepare_mvsa_archive(
            args.archive, work_dir=args.work_dir, config=config, overwrite=args.overwrite
        )
        print(json.dumps(report, indent=2))
    elif args.command == "extract":
        extract_mvsa_clip_features(
            work_dir=args.work_dir,
            config=config,
            device=args.device,
            model_path=args.model_path,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            text_batch_size=args.text_batch_size,
            image_batch_size=args.image_batch_size,
            overwrite=args.overwrite,
        )
        print(f"[extract] saved features in {args.work_dir / 'features'}")
    elif args.command == "train":
        sel = train_and_predict_mvsa(
            work_dir=args.work_dir,
            config=config,
            device=args.device,
            use_reported_epochs=args.use_reported_epochs,
            overwrite=args.overwrite,
        )
        print(json.dumps({"selected_epochs": {m: r["selected_epoch"] for m, r in sel["methods"].items()}}, indent=2))
    elif args.command == "score":
        res = score_mvsa_predictions(work_dir=args.work_dir, config=config)
        print(json.dumps(res["ranking"], indent=2))
    elif args.command == "all":
        prep = prepare_mvsa_archive(
            args.archive, work_dir=args.work_dir, config=config, overwrite=args.overwrite
        )
        print(json.dumps(prep, indent=2))
        extract_mvsa_clip_features(
            work_dir=args.work_dir,
            config=config,
            device=args.device,
            model_path=args.model_path,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            overwrite=args.overwrite,
        )
        train_and_predict_mvsa(
            work_dir=args.work_dir,
            config=config,
            device=args.device,
            use_reported_epochs=args.use_reported_epochs,
            overwrite=args.overwrite,
        )
        res = score_mvsa_predictions(work_dir=args.work_dir, config=config)
        print(json.dumps(res["ranking"], indent=2))


if __name__ == "__main__":
    main()
