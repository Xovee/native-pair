#!/usr/bin/env python3
"""Run zero-shot Qwen3-VL-8B-Instruct native-pair evaluation on Humanitarian-5.

Note: Requires ``transformers>=4.57.1`` for Qwen3-VL architecture support.

Subcommands:
- ``preflight``: Verify KV-cached 5-way branching against full prefills and 25
  complete uncached candidate continuations on 16 probe posts.
- ``predict``: Run resumable chunked 5-rotation inference across all 17,912 posts.
- ``score``: Score independent vs. joint forecasts, single-rotation sensitivity,
  and pilot-excluded sensitivity.
- ``all``: Run ``preflight`` -> ``predict`` -> ``score``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisis_pair.qwen3vl import (  # noqa: E402
    Qwen3VLNativePairEvaluator,
    load_qwen_manifest,
    run_qwen3vl_inference,
    run_qwen3vl_preflight,
    score_qwen3vl_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "qwen3vl.json",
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
        default=REPO_ROOT / "runs" / "qwen3vl",
        help="Working directory for preflight reports, prediction chunks, and scores.",
    )

    gpu_opts = argparse.ArgumentParser(add_help=False)
    gpu_opts.add_argument("--image-root", type=Path, required=True, help="CrisisMMD root containing data_image/.")
    gpu_opts.add_argument("--model-path", type=Path, help="Optional local Qwen3-VL-8B-Instruct snapshot directory.")
    gpu_opts.add_argument("--cache-dir", type=Path, help="Optional Hugging Face cache directory.")
    gpu_opts.add_argument("--local-files-only", action="store_true")
    gpu_opts.add_argument("--device", default="cuda:0")

    sub.add_parser("preflight", parents=[common, gpu_opts], help="Run KV-cache numerical equivalence preflight.")
    sub.add_parser("predict", parents=[common, gpu_opts], help="Run resumable 5-rotation inference on 17,912 posts.")
    sub.add_parser("score", parents=[common], help="Score chunked predictions and run 20,000-draw event bootstrap.")
    sub.add_parser("all", parents=[common, gpu_opts], help="Run preflight -> predict -> score.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = load_qwen_manifest(args.manifest, config)

    if args.command == "score":
        result = score_qwen3vl_predictions(
            manifest,
            config=config,
            chunk_dir=args.work_dir / "chunks",
            output_path=args.work_dir / "scores.json",
        )
        print(json.dumps(result["primary"]["equal_event_means"], indent=2))
        return

    evaluator = Qwen3VLNativePairEvaluator(
        config,
        device=args.device,
        model_path=args.model_path,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    if args.command in ("preflight", "all"):
        report = run_qwen3vl_preflight(
            evaluator,
            manifest,
            image_root=args.image_root,
            output_dir=args.work_dir,
        )
        print(
            json.dumps(
                {
                    "preflight_passed": report["all_checks_passed"],
                    "max_ll_diff": report["max_candidate_log_likelihood_difference"],
                },
                indent=2,
            )
        )
    if args.command in ("predict", "all"):
        run_qwen3vl_inference(
            evaluator,
            manifest,
            image_root=args.image_root,
            output_dir=args.work_dir,
        )
    if args.command == "all":
        result = score_qwen3vl_predictions(
            manifest,
            config=config,
            chunk_dir=args.work_dir / "chunks",
            output_path=args.work_dir / "scores.json",
        )
        print(json.dumps(result["primary"]["equal_event_means"], indent=2))


if __name__ == "__main__":
    main()
