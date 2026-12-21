"""End-to-end CLIP ViT-L/14 fine-tuning for native ordered-pair prediction.

Unlike the primary frozen-feature experiment, this module updates all CLIP text
and vision transformer blocks, both modality projection layers, and the two-layer
native-pair MLP heads (``q0`` vs. ``direct``) while keeping only CLIP's unused
contrastive ``logit_scale`` parameter frozen.

Key protocol details (Section 5.4 and Technical Appendix Section D.1):
- Precision: BF16 autocast inside CLIP encoders on CUDA; L2-normalized features,
  MLP heads, NLL objective, parameters, and AdamW moments remain in FP32.
- Equal-source-event minibatch weighting: each training post in source event
  ``e`` receives weight ``n / (E * n_e)`` so uniform row minibatches estimate
  the equal-event risk across the ``E`` active source disasters.
- Source-only selection: for outer fold index ``i``, source validation uses
  event ``(i + 1) mod 7`` and fits on the remaining five source events at
  seed 13 across encoder LRs ``{1e-5, 3e-5}`` (head LR ``10x``) and epochs
  ``{1, 2, 3}``, choosing the earliest epoch (then lower LR) strictly within
  0.005 nats of minimum source-validation joint NLL.
"""

from __future__ import annotations

import hashlib
from itertools import product
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor

from .scoring import score_native_joint_log_probabilities


CLIP_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _pooled_features(output: object) -> Tensor:
    if isinstance(output, Tensor):
        return output
    pooled = getattr(output, "pooler_output", None)
    if not isinstance(pooled, Tensor):
        raise TypeError(f"Unsupported CLIP feature output type: {type(output)!r}")
    return pooled


def set_full_clip_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch with TF32 disabled."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def load_humanitarian_manifest(manifest_path: Path, expected_events: Sequence[str]) -> pd.DataFrame:
    """Load a prepared Humanitarian-5 manifest and ensure deterministic 0..N-1 row indices."""
    frame = pd.read_csv(
        manifest_path,
        sep="\t",
        dtype={"sample_id": str, "tweet_id": str, "image_id": str},
        keep_default_na=False,
    )
    required = {
        "sample_id",
        "event_name",
        "tweet_text",
        "image_relpath",
        "label_text_id",
        "label_image_id",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Manifest {manifest_path} is missing columns: {missing}")
    if set(frame["event_name"]) != set(expected_events):
        raise ValueError("Manifest event set differs from configured events")
    frame = frame.copy().reset_index(drop=True)
    if "row_index" not in frame.columns:
        frame["row_index"] = np.arange(len(frame), dtype=np.int64)
    else:
        frame["row_index"] = frame["row_index"].astype(np.int64)
    frame["label_text_id"] = frame["label_text_id"].astype(np.int64)
    frame["label_image_id"] = frame["label_image_id"].astype(np.int64)
    return frame


def _load_clip_backbone(
    *,
    model_id: str,
    revision: str | None,
    model_path: Path | None = None,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> CLIPModel:
    if model_path is not None:
        return CLIPModel.from_pretrained(
            str(model_path),
            local_files_only=True,
            attn_implementation="sdpa",
        )
    return CLIPModel.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        attn_implementation="sdpa",
    )


def _load_clip_processor(
    *,
    model_id: str,
    revision: str | None,
    model_path: Path | None = None,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> CLIPProcessor:
    if model_path is not None:
        return CLIPProcessor.from_pretrained(
            str(model_path),
            local_files_only=True,
            use_fast=False,
        )
    return CLIPProcessor.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        use_fast=False,
    )


class EndToEndPairModel(nn.Module):
    """End-to-end CLIP ViT-L/14 backbone paired with ``q0`` or ``direct`` heads."""

    def __init__(
        self,
        method: str,
        *,
        num_classes: int = 5,
        hidden_dim: int = 256,
        model_id: str = "openai/clip-vit-large-patch14",
        revision: str | None = "32bd64288804d66eefd0ccbe215aa642df71cc41",
        model_path: Path | None = None,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.method = method
        self.num_classes = num_classes
        self.clip = _load_clip_backbone(
            model_id=model_id,
            revision=revision,
            model_path=model_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        # Only CLIP's contrastive temperature scalar is unused and frozen.
        self.clip.logit_scale.requires_grad_(False)

        def make_head(in_dim: int, out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_dim),
            )

        embed_dim = int(self.clip.config.projection_dim)
        if method == "q0":
            self.text_head = make_head(embed_dim, num_classes)
            self.image_head = make_head(embed_dim, num_classes)
        elif method == "direct":
            self.pair_head = make_head(2 * embed_dim, num_classes * num_classes)
        else:
            raise ValueError(f"Unsupported full-CLIP method: {method!r}")

    def forward(self, pixels: Tensor, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        use_bf16 = pixels.device.type == "cuda"
        with torch.autocast(
            device_type=pixels.device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            text_raw = _pooled_features(
                self.clip.get_text_features(
                    input_ids=input_ids, attention_mask=attention_mask
                )
            )
            image_raw = _pooled_features(
                self.clip.get_image_features(pixel_values=pixels)
            )
        text = F.normalize(text_raw.float(), dim=-1)
        image = F.normalize(image_raw.float(), dim=-1)
        if self.method == "q0":
            log_pt = F.log_softmax(self.text_head(text), dim=-1)
            log_pv = F.log_softmax(self.image_head(image), dim=-1)
            return (log_pt[:, :, None] + log_pv[:, None, :]).flatten(1)
        return F.log_softmax(
            self.pair_head(torch.cat([text, image], dim=-1)), dim=-1
        )


def preprocess_clip_cache(
    manifest: pd.DataFrame,
    *,
    image_root: Path,
    cache_dir: Path,
    model_id: str,
    revision: str | None,
    model_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Build a verified uint8 224x224 crop and 77-token cache for fast epoch passes."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    processor = _load_clip_processor(
        model_id=model_id,
        revision=revision,
        model_path=model_path,
        cache_dir=hf_cache_dir,
        local_files_only=local_files_only,
    )
    pixels = np.lib.format.open_memmap(
        cache_dir / "pixels.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(manifest), 3, 224, 224),
    )
    start = time.perf_counter()
    check_sha = "image_sha256" in manifest.columns
    for idx, row in enumerate(manifest.itertuples(index=False)):
        rel = str(row.image_relpath).replace("\\", "/")
        img_path = image_root / rel
        if check_sha and getattr(row, "image_sha256", ""):
            if _sha256_file(img_path) != str(row.image_sha256):
                raise ValueError(f"Image SHA-256 mismatch for sample {row.sample_id}")
        with Image.open(img_path) as image:
            cropped = processor.image_processor(
                images=image.convert("RGB"),
                return_tensors="np",
                do_rescale=False,
                do_normalize=False,
            )["pixel_values"][0]
            if cropped.dtype != np.uint8:
                raise TypeError(f"Expected uint8 image crop, got {cropped.dtype}")
            pixels[idx] = cropped
    pixels.flush()

    tokenized = processor.tokenizer(
        manifest["tweet_text"].astype(str).tolist(),
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="np",
    )
    np.savez(
        cache_dir / "tokens.npz",
        input_ids=tokenized["input_ids"],
        attention_mask=tokenized["attention_mask"],
    )
    np.save(
        cache_dir / "row_index.npy",
        manifest["row_index"].to_numpy(dtype=np.int64),
    )

    # Confirm bit-exact equivalence between uint8 cache + FP32 normalization and CLIPImageProcessor.
    first_path = image_root / str(manifest.iloc[0]["image_relpath"]).replace("\\", "/")
    with Image.open(first_path) as first_img:
        reference = processor.image_processor(
            images=first_img.convert("RGB"), return_tensors="np"
        )["pixel_values"][0]
    mean = np.array(processor.image_processor.image_mean, dtype=np.float32)[:, None, None]
    std = np.array(processor.image_processor.image_std, dtype=np.float32)[:, None, None]
    actual = (pixels[0].astype(np.float32) / 255.0 - mean) / std
    if not np.allclose(reference, actual, atol=1e-6, rtol=0.0):
        raise RuntimeError("Cached uint8 preprocessing differs from CLIPImageProcessor")

    report = {
        "rows": int(len(manifest)),
        "seconds": time.perf_counter() - start,
        "max_processor_diff": float(np.max(np.abs(reference - actual))),
    }
    _write_json(cache_dir / "cache_info.json", report)
    return report


class PreprocessedClipCache:
    """Memory-mapped reader for preprocessed uint8 crops and token IDs."""

    def __init__(self, cache_dir: Path, device: torch.device) -> None:
        self.pixels = np.load(cache_dir / "pixels.npy", mmap_mode="r")
        tokens = np.load(cache_dir / "tokens.npz")
        self.input_ids = tokens["input_ids"]
        self.attention_mask = tokens["attention_mask"]
        self.rows = np.load(cache_dir / "row_index.npy")
        self.lookup = {int(r): idx for idx, r in enumerate(self.rows)}
        self.device = device
        self.mean = torch.tensor(CLIP_IMAGE_MEAN, dtype=torch.float32, device=device)[
            None, :, None, None
        ]
        self.std = torch.tensor(CLIP_IMAGE_STD, dtype=torch.float32, device=device)[
            None, :, None, None
        ]

    def batch(self, row_indices: Sequence[int] | np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
        idx = np.array([self.lookup[int(r)] for r in row_indices], dtype=np.int64)
        non_blocking = self.device.type == "cuda"
        pixels = (
            torch.from_numpy(np.array(self.pixels[idx]))
            .to(self.device, non_blocking=non_blocking)
            .float()
            .div_(255.0)
            .sub_(self.mean)
            .div_(self.std)
        )
        ids = torch.from_numpy(self.input_ids[idx]).to(
            self.device, non_blocking=non_blocking
        )
        mask = torch.from_numpy(self.attention_mask[idx]).to(
            self.device, non_blocking=non_blocking
        )
        return pixels, ids, mask


def _build_optimizer(
    model: EndToEndPairModel,
    encoder_lr: float,
    config: Mapping[str, Any],
    device: torch.device,
) -> torch.optim.AdamW:
    head_mult = float(config["head_learning_rate_multiplier"])
    opt_cfg = config["optimizer"]
    backbone_params = [p for p in model.clip.parameters() if p.requires_grad]
    head_params = [
        p
        for name, p in model.named_parameters()
        if not name.startswith("clip.") and p.requires_grad
    ]
    kwargs: dict[str, Any] = {
        "weight_decay": float(opt_cfg["weight_decay"]),
        "betas": tuple(float(x) for x in opt_cfg["betas"]),
        "eps": float(opt_cfg["epsilon"]),
    }
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(encoder_lr)},
            {"params": head_params, "lr": float(encoder_lr) * head_mult},
        ],
        **kwargs,
    )


@torch.no_grad()
def predict_full_clip(
    model: EndToEndPairModel,
    cache: PreprocessedClipCache,
    row_indices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Return canonicalized FP64 log-probabilities with shape ``(N, K*K)``."""
    model.eval()
    outputs: list[np.ndarray] = []
    for start in range(0, len(row_indices), batch_size):
        logits = (
            model(*cache.batch(row_indices[start : start + batch_size]))
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        logits -= np.logaddexp.reduce(logits, axis=1)[:, None]
        if not np.isfinite(logits).all():
            raise FloatingPointError("Non-finite full-CLIP log-probability prediction")
        outputs.append(logits)
    return np.concatenate(outputs, axis=0)


def fit_full_clip(
    cache: PreprocessedClipCache,
    train_frame: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    method: str,
    seed: int,
    encoder_lr: float,
    epochs: int,
    device: torch.device,
    validation_frame: pd.DataFrame | None = None,
    model_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> tuple[EndToEndPairModel, list[dict[str, Any]]]:
    """Fit ``EndToEndPairModel`` for ``epochs`` passes with equal-event row weights."""
    k = int(config["num_classes"])
    batch_size = int(config["batch_size"])
    grad_clip = float(config["optimizer"]["gradient_clip"])

    set_full_clip_seed(seed)
    model = EndToEndPairModel(
        method,
        num_classes=k,
        hidden_dim=int(config["hidden_dim"]),
        model_id=str(config["backbone"]),
        revision=str(config["pretrained_revision"]),
        model_path=model_path,
        cache_dir=hf_cache_dir,
        local_files_only=local_files_only,
    ).to(device)
    opt = _build_optimizer(model, encoder_lr, config, device)

    counts = train_frame.groupby("event_name").size().to_dict()
    num_events = len(counts)
    weights = np.array(
        [len(train_frame) / (num_events * counts[e]) for e in train_frame["event_name"]],
        dtype=np.float32,
    )
    targets = (
        train_frame["label_text_id"] * k + train_frame["label_image_id"]
    ).to_numpy(dtype=np.int64)
    rows = train_frame["row_index"].to_numpy(dtype=np.int64)

    history: list[dict[str, Any]] = []
    checked_gradients = False
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = np.random.default_rng(
            np.random.SeedSequence([seed, epoch])
        ).permutation(len(rows))
        total_loss = 0.0
        for start in range(0, len(rows), batch_size):
            pick = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            log_probs = model(*cache.batch(rows[pick]))
            y = torch.from_numpy(targets[pick]).to(device)
            w = torch.from_numpy(weights[pick]).to(device)
            loss = (F.nll_loss(log_probs, y, reduction="none") * w).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite full-CLIP training loss")
            loss.backward()
            if not checked_gradients:
                bad = [
                    n
                    for n, p in model.named_parameters()
                    if p.requires_grad
                    and (p.grad is None or not bool(torch.isfinite(p.grad).all()))
                ]
                if bad:
                    raise RuntimeError(f"Missing or non-finite gradients: {bad[:3]}")
                checked_gradients = True
            nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip, error_if_nonfinite=True
            )
            opt.step()
            total_loss += float(loss.detach()) * len(pick)
        if device.type == "cuda":
            torch.cuda.synchronize()
        record: dict[str, Any] = {
            "epoch": epoch,
            "weighted_training_nll": total_loss / len(rows),
            "training_seconds": time.perf_counter() - t0,
        }
        if validation_frame is not None:
            val_preds = predict_full_clip(
                model,
                cache,
                validation_frame["row_index"].to_numpy(dtype=np.int64),
                batch_size,
            )
            val_y = (
                validation_frame["label_text_id"] * k
                + validation_frame["label_image_id"]
            ).to_numpy(dtype=np.int64)
            record["source_validation_joint_nll"] = float(
                -val_preds[np.arange(len(val_y)), val_y].mean()
            )
        history.append(record)
    return model, history


def select_full_clip_hyperparameters(
    cache: PreprocessedClipCache,
    manifest: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    output_dir: Path,
    device: torch.device,
    model_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Select ``(lr, epoch)`` per outer fold on rotated source event ``(i+1) mod 7``."""
    events = list(config["events"])
    methods = list(config["methods"])
    lrs = [float(x) for x in config["encoder_learning_rates"]]
    epoch_candidates = [int(x) for x in config["epoch_candidates"]]
    max_epoch = max(epoch_candidates)
    seed = int(config["selection_seed"])
    tie = float(config["nll_tie"])

    selected: dict[str, Any] = {}
    for outer_idx, outer_event in enumerate(events):
        val_event = events[(outer_idx + 1) % len(events)]
        train_events = [e for e in events if e not in (outer_event, val_event)]
        train_df = manifest[manifest["event_name"].isin(train_events)].reset_index(drop=True)
        val_df = manifest[manifest["event_name"].eq(val_event)].reset_index(drop=True)
        selected[outer_event] = {}

        for method in methods:
            candidates: list[dict[str, Any]] = []
            for lr in lrs:
                traj_path = output_dir / "selection_runs" / outer_event / f"{method}-lr{lr:g}.json"
                if traj_path.is_file():
                    history = json.loads(traj_path.read_text(encoding="utf-8"))["history"]
                else:
                    print(
                        f"[select] outer={outer_event} val={val_event} method={method} lr={lr:g}",
                        flush=True,
                    )
                    model, history = fit_full_clip(
                        cache,
                        train_df,
                        config=config,
                        method=method,
                        seed=seed,
                        encoder_lr=lr,
                        epochs=max_epoch,
                        device=device,
                        validation_frame=val_df,
                        model_path=model_path,
                        hf_cache_dir=hf_cache_dir,
                        local_files_only=local_files_only,
                    )
                    _write_json(
                        traj_path,
                        {
                            "outer_event": outer_event,
                            "validation_event": val_event,
                            "training_events": train_events,
                            "method": method,
                            "lr": lr,
                            "seed": seed,
                            "history": history,
                        },
                    )
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                for item in history:
                    if int(item["epoch"]) in epoch_candidates:
                        candidates.append(
                            {
                                "lr": lr,
                                "epoch": int(item["epoch"]),
                                "source_validation_joint_nll": float(
                                    item["source_validation_joint_nll"]
                                ),
                            }
                        )
            best = min(c["source_validation_joint_nll"] for c in candidates)
            eligible = [
                c
                for c in candidates
                if c["source_validation_joint_nll"] - best < tie
            ]
            chosen = min(eligible, key=lambda c: (c["epoch"], c["lr"]))
            selected[outer_event][method] = {
                "validation_event": val_event,
                "training_events": train_events,
                "candidates": candidates,
                "chosen": chosen,
            }

    payload = {
        "selection_seed": seed,
        "nll_tie": tie,
        "selected": selected,
    }
    _write_json(output_dir / "selection.json", payload)
    return payload


def run_full_clip_outer_folds(
    cache: PreprocessedClipCache,
    manifest: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    selected_hyperparameters: Mapping[str, Mapping[str, Mapping[str, Any]]],
    output_dir: Path,
    device: torch.device,
    save_checkpoints: bool = False,
    overwrite: bool = False,
    model_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> None:
    """Refit all 42 outer cells (7 events x 3 seeds x 2 methods) on 6 source events."""
    k = int(config["num_classes"])
    batch_size = int(config["batch_size"])
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for outer_event in config["events"]:
        train_df = manifest[manifest["event_name"].ne(outer_event)].reset_index(drop=True)
        target_df = (
            manifest[manifest["event_name"].eq(outer_event)]
            .sort_values("row_index")
            .reset_index(drop=True)
        )
        for seed in config["outer_seeds"]:
            for method in config["methods"]:
                cell_name = f"{outer_event}--{method}--seed{seed}"
                pred_path = pred_dir / f"{cell_name}.npz"
                if pred_path.is_file() and not overwrite:
                    print(f"[outer] skipping existing {cell_name}", flush=True)
                    continue
                chosen = selected_hyperparameters[outer_event][method]
                lr = float(chosen["lr"])
                epoch = int(chosen["epoch"])
                print(
                    f"[outer] fitting {cell_name} (lr={lr:g}, epoch={epoch})",
                    flush=True,
                )
                model, history = fit_full_clip(
                    cache,
                    train_df,
                    config=config,
                    method=method,
                    seed=int(seed),
                    encoder_lr=lr,
                    epochs=epoch,
                    device=device,
                    model_path=model_path,
                    hf_cache_dir=hf_cache_dir,
                    local_files_only=local_files_only,
                )
                joint_log_probs = predict_full_clip(
                    model,
                    cache,
                    target_df["row_index"].to_numpy(dtype=np.int64),
                    batch_size,
                ).reshape(-1, k, k)
                np.savez_compressed(
                    pred_path,
                    row_index=target_df["row_index"].to_numpy(dtype=np.int64),
                    sample_id=target_df["sample_id"].to_numpy(dtype=str),
                    joint_log_probs=joint_log_probs,
                )
                _write_json(
                    output_dir / "training_logs" / f"{cell_name}.json",
                    {
                        "cell": cell_name,
                        "event": outer_event,
                        "method": method,
                        "seed": int(seed),
                        "chosen": {"lr": lr, "epoch": epoch},
                        "history": history,
                    },
                )
                if save_checkpoints:
                    ckpt_dir = output_dir / "checkpoints"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "state_dict": {
                                name: tensor.detach().cpu()
                                for name, tensor in model.state_dict().items()
                            },
                            "method": method,
                            "chosen": {"lr": lr, "epoch": epoch},
                            "seed": int(seed),
                            "outer_event": outer_event,
                        },
                        ckpt_dir / f"{cell_name}.pt",
                    )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def score_full_clip_predictions(
    manifest: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    prediction_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Score all 42 full-CLIP outer cells and compute paired event bootstrap CIs."""
    events = list(config["events"])
    methods = list(config["methods"])
    seeds = [int(s) for s in config["outer_seeds"]]

    cells: list[dict[str, Any]] = []
    for event in events:
        truth = (
            manifest[manifest["event_name"].eq(event)]
            .sort_values("row_index")
            .reset_index(drop=True)
        )
        for method in methods:
            for seed in seeds:
                cell_name = f"{event}--{method}--seed{seed}"
                pred_path = prediction_dir / f"{cell_name}.npz"
                if not pred_path.is_file():
                    raise FileNotFoundError(f"Missing prediction cell: {pred_path}")
                with np.load(pred_path, allow_pickle=False) as pred:
                    if not np.array_equal(
                        pred["sample_id"].astype(str),
                        truth["sample_id"].to_numpy(dtype=str),
                    ):
                        raise ValueError(f"Sample ID mismatch in {pred_path}")
                    metrics = score_native_joint_log_probabilities(
                        pred["joint_log_probs"],
                        truth["label_text_id"].to_numpy(dtype=np.int64),
                        truth["label_image_id"].to_numpy(dtype=np.int64),
                    )
                cells.append(
                    {
                        "event": event,
                        "method": method,
                        "seed": seed,
                        "metrics": metrics,
                    }
                )

    keys = [
        "joint_nll",
        "relation_mass_nll",
        "conditional_pair_nll",
        "pair_macro_f1_fixed_k_squared",
    ]
    populations = ["full", "natural_agreement", "natural_disagreement"]
    event_metrics: dict[str, Any] = {}
    for event in events:
        event_metrics[event] = {}
        for method in methods:
            event_metrics[event][method] = {
                pop: {
                    key: float(
                        np.mean(
                            [
                                c["metrics"]["populations"][pop][key]
                                for c in cells
                                if c["event"] == event and c["method"] == method
                            ]
                        )
                    )
                    for key in keys
                }
                for pop in populations
            }

    equal_event_summary = {
        method: {
            pop: {
                key: float(np.mean([event_metrics[e][method][pop][key] for e in events]))
                for key in keys
            }
            for pop in populations
        }
        for method in methods
    }

    n_events = len(events)
    replicates = int(config["bootstrap_replicates"])
    boot_seed = int(config["bootstrap_seed"])
    rng = np.random.default_rng(boot_seed)
    boot_indices = rng.integers(0, n_events, size=(replicates, n_events))
    signs = np.array(list(product([-1.0, 1.0], repeat=n_events)))
    # Two-sided 95% critical value for Student t with df = 6.
    t6_crit = 2.446911851

    inference: dict[str, Any] = {}
    for pop in populations:
        inference[pop] = {}
        for key in keys:
            diffs = np.array(
                [
                    event_metrics[e]["direct"][pop][key]
                    - event_metrics[e]["q0"][pop][key]
                    for e in events
                ],
                dtype=np.float64,
            )
            observed = float(diffs.mean())
            ci_boot = np.quantile(
                diffs[boot_indices].mean(axis=1), [0.025, 0.975]
            ).tolist()
            se = float(diffs.std(ddof=1) / np.sqrt(n_events))
            exact_p = float(
                np.mean(np.abs((signs * diffs).mean(axis=1)) >= abs(observed) - 1e-14)
            )
            inference[pop][key] = {
                "direct_minus_q0": observed,
                "event_effects": dict(zip(events, diffs.tolist())),
                "paired_event_bootstrap_ci95": ci_boot,
                "paired_t6_ci95": [observed - t6_crit * se, observed + t6_crit * se],
                "exact_event_signflip_two_sided_p": exact_p,
            }

    report = {
        "task": str(config["task"]),
        "backbone": str(config["backbone"]),
        "cells": cells,
        "equal_event_seed_averaged": equal_event_summary,
        "event_seed_averaged": event_metrics,
        "uncertainty": {
            "unit": "event, after averaging the three paired seeds within event",
            "event_count": n_events,
            "seeds_are_not_independent_events": True,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": boot_seed,
            "inference": inference,
        },
    }
    _write_json(output_path, report)
    return report


__all__ = [
    "EndToEndPairModel",
    "PreprocessedClipCache",
    "fit_full_clip",
    "load_humanitarian_manifest",
    "predict_full_clip",
    "preprocess_clip_cache",
    "run_full_clip_outer_folds",
    "score_full_clip_predictions",
    "select_full_clip_hyperparameters",
    "set_full_clip_seed",
]
