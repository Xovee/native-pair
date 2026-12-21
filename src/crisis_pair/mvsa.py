"""MVSA-Single native-pair sentiment preparation, training, and group bootstrap.

Protocol summary (Section 5.4 and Technical Appendix Section D.3):
- Official ``MVSA_Single.zip`` (SHA-256 ``74396370...``) contains 4,869 pairs
  with native three-class ``(text, image)`` sentiment labels in
  ``{negative, neutral, positive}``; text files use ``GB18030`` encoding.
- Duplicate-group-disjoint split: a label-blind transitive graph connects pairs
  sharing exact image bytes (SHA-256), normalized text (NFKC + casefold +
  whitespace collapse), or 64-bit DCT perceptual hash Hamming distance ``<= 4``
  (exact BK-tree search). Whole connected components (4,611 groups) are ordered
  by keyed SHA-256 (``seed = 20261025``) into 60/20/20 train/val/test splits
  (2,921 / 974 / 974 pairs; 911 test groups; 509 test pairs in ``A``, 465 in ``D``).
- Inference uses a 2,000-draw paired duplicate-group cluster bootstrap
  (``seed = 20261025``) over the three-seed mean per-pair loss coordinates.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import unicodedata
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from .features import load_frozen_feature_table
from .models import build_model
from .projection import canonicalize_joint_log_probs
from .scoring import RANK_TIE_TOLERANCE, score_native_joint_log_probabilities
from .training import FitSettings, TensorSplit, fit_checkpoints, resolve_device, set_deterministic_seed


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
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


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def normalize_mvsa_text(value: str) -> str:
    """NFKC + casefold + whitespace collapse for exact duplicate text grouping."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def phash64(image_bytes: bytes) -> int:
    """Compute a 64-bit median-thresholded 8x8 low-frequency DCT perceptual hash."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        pixels = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    n = np.arange(32, dtype=np.float64)
    dct_basis = np.cos(np.pi / 64.0 * np.arange(8)[:, None] * (2 * n + 1)[None, :])
    low_freq = dct_basis @ pixels @ dct_basis.T
    bits = (low_freq > np.median(low_freq)).ravel()
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, idx: int) -> int:
        while self.parent[idx] != idx:
            self.parent[idx] = self.parent[self.parent[idx]]
            idx = self.parent[idx]
        return idx

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def grouped_duplicate_split(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    max_hamming_distance: int,
    split_fractions: Sequence[float] = (0.6, 0.2, 0.2),
) -> dict[str, Any]:
    """Build a label-blind duplicate graph (exact SHA + BK-tree pHash) and split whole components."""
    uf = _UnionFind(len(rows))
    matches = {"image_sha256": 0, "normalized_text_sha256": 0, "phash": 0}
    for field in ("image_sha256", "normalized_text_sha256"):
        seen: dict[str, int] = {}
        for idx, row in enumerate(rows):
            key = str(row[field])
            if key in seen:
                uf.union(idx, seen[key])
                matches[field] += 1
            else:
                seen[key] = idx

    # Exact BK-tree search over 64-bit perceptual hashes within Hamming radius <= max_hamming_distance.
    tree: list[tuple[int, int, dict[int, int]]] = []
    for idx, row in enumerate(rows):
        value = int(str(row["phash64"]), 16)
        pending = [0] if tree else []
        while pending:
            node = pending.pop()
            old_val, other_idx, children = tree[node]
            dist = (value ^ old_val).bit_count()
            if dist <= max_hamming_distance:
                uf.union(idx, other_idx)
                matches["phash"] += 1
            pending.extend(
                child
                for edge, child in children.items()
                if dist - max_hamming_distance <= edge <= dist + max_hamming_distance
            )
        if not tree:
            tree.append((value, idx, {}))
        else:
            node = 0
            while True:
                old_val, _, children = tree[node]
                dist = (value ^ old_val).bit_count()
                if dist == 0:
                    break
                if dist not in children:
                    children[dist] = len(tree)
                    tree.append((value, idx, {}))
                    break
                node = children[dist]

    groups: dict[int, list[int]] = {}
    for idx in range(len(rows)):
        groups.setdefault(uf.find(idx), []).append(idx)

    ordered: list[tuple[str, str, list[int]]] = []
    for members in groups.values():
        group_id = _sha256_bytes(
            "\n".join(sorted(str(rows[i]["sample_id"]) for i in members)).encode("utf-8")
        )
        sort_key = _sha256_bytes(f"{seed}\0{group_id}".encode("utf-8"))
        ordered.append((sort_key, group_id, members))
    ordered.sort()
    if len(ordered) < 3:
        raise ValueError("Need at least three duplicate groups to form train/val/test")

    f_train = float(split_fractions[0])
    f_trainval = float(split_fractions[0] + split_fractions[1])
    cumulative = np.cumsum([len(item[2]) for item in ordered])
    first = min(
        range(1, len(ordered) - 1),
        key=lambda b: (abs(int(cumulative[b - 1]) - f_train * len(rows)), b),
    )
    second = min(
        range(first + 1, len(ordered)),
        key=lambda b: (abs(int(cumulative[b - 1]) - f_trainval * len(rows)), b),
    )
    for pos, (_, group_id, members) in enumerate(ordered):
        split = "train" if pos < first else "val" if pos < second else "test"
        for idx in members:
            rows[idx]["group_id"] = group_id
            rows[idx]["split"] = split

    split_rows = {
        split: sum(r["split"] == split for r in rows)
        for split in ("train", "val", "test")
    }
    split_groups = {
        split: len({r["group_id"] for r in rows if r["split"] == split})
        for split in ("train", "val", "test")
    }
    return {
        "rows": len(rows),
        "groups": len(groups),
        "largest_group": max(map(len, groups.values())),
        "split_rows": split_rows,
        "split_groups": split_groups,
        "edge_matches": matches,
    }


def prepare_mvsa_archive(
    archive_path: Path,
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Verify MVSA_Single.zip, decode GB18030 text, and build group-disjoint manifests."""
    if _sha256_file(archive_path) != str(config["archive_sha256"]):
        raise ValueError(
            f"MVSA_Single.zip SHA-256 mismatch (expected {config['archive_sha256']})"
        )
    data_dir = work_dir / "data"
    if (data_dir / "manifest.tsv").is_file() and not overwrite:
        return json.loads((data_dir / "preparation_report.json").read_text(encoding="utf-8"))
    images_dir = data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    labels: dict[str, tuple[int, int]] = {}
    label_names = list(config["labels"])
    encoding = str(config["text_encoding"])

    with zipfile.ZipFile(archive_path) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate member names inside MVSA_Single.zip")
        tables = [n for n in names if Path(n).name == "labelResultAll.txt"]
        if len(tables) != 1:
            raise ValueError("Expected exactly one labelResultAll.txt in archive")
        reader = csv.reader(
            io.StringIO(zf.read(tables[0]).decode("utf-8-sig")), delimiter="\t"
        )
        if next(reader) != ["ID", "text,image"]:
            raise ValueError("Unexpected labelResultAll.txt header")
        for rec in reader:
            if len(rec) != 2:
                raise ValueError(f"Invalid label row: {rec}")
            key, raw_pair = rec
            pair = raw_pair.split(",")
            if key in labels or len(pair) != 2:
                raise ValueError(f"Duplicate or malformed label pair for ID {key}")
            labels[key] = (label_names.index(pair[0]), label_names.index(pair[1]))

        image_members = {Path(n).stem: n for n in names if n.lower().endswith(".jpg")}
        text_members = {
            Path(n).stem: n
            for n in names
            if n.lower().endswith(".txt") and n != tables[0]
        }
        expected_rows = int(config["expected_rows"])
        if (
            len(image_members) != expected_rows
            or set(image_members) != set(text_members)
            or set(image_members) != set(labels)
        ):
            raise ValueError("Image, text, and label ID sets do not match")

        for key in sorted(image_members, key=lambda x: (int(x), x)):
            img_bytes = zf.read(image_members[key])
            raw_txt = zf.read(text_members[key])
            text = raw_txt.decode(encoding, errors="strict")
            if text.encode(encoding, errors="strict") != raw_txt or not normalize_mvsa_text(text):
                raise ValueError(f"Strict {encoding} round-trip failed for ID {key}")
            phash = phash64(img_bytes)
            img_out = images_dir / f"{key}.jpg"
            img_out.write_bytes(img_bytes)
            rows.append(
                {
                    "sample_id": f"mvsa-single-{key}",
                    "event_name": str(config["dataset"]),
                    "tweet_id": key,
                    "image_id": key,
                    "tweet_text": text,
                    "image_relpath": f"images/{key}.jpg",
                    "image_sha256": _sha256_bytes(img_bytes),
                    "text_raw_sha256": _sha256_bytes(raw_txt),
                    "normalized_text_sha256": _sha256_bytes(
                        normalize_mvsa_text(text).encode("utf-8")
                    ),
                    "phash64": f"{phash:016x}",
                    "label_text_id": labels[key][0],
                    "label_image_id": labels[key][1],
                }
            )

    report = grouped_duplicate_split(
        rows,
        seed=int(config["split_seed"]),
        max_hamming_distance=int(config["phash_max_distance"]),
        split_fractions=tuple(float(x) for x in config["split_fractions"]),
    )
    fields = list(rows[0].keys())
    _write_tsv(data_dir / "manifest.tsv", rows, fields)
    report_payload = {**report, "encoding": encoding}
    _write_json(data_dir / "preparation_report.json", report_payload)
    return report_payload


def extract_mvsa_clip_features(
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    device: str = "cuda",
    model_path: Path | None = None,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
    text_batch_size: int = 256,
    image_batch_size: int = 96,
    overwrite: bool = False,
) -> None:
    """Extract frozen L2-normalized CLIP ViT-L/14 features for MVSA-Single."""
    data_dir = work_dir / "data"
    feat_dir = work_dir / "features"
    if (feat_dir / "text_features.npy").is_file() and not overwrite:
        return
    rows = _read_tsv(data_dir / "manifest.tsv")
    if len(rows) != int(config["expected_rows"]):
        raise ValueError("Prepared MVSA manifest row count mismatch")

    fe_cfg = config["feature_extractor"]
    source = str(model_path) if model_path is not None else str(fe_cfg["model_id"])
    revision = None if model_path is not None else str(fe_cfg["revision"])
    local_only = True if model_path is not None else local_files_only

    torch_device = resolve_device(device)
    processor = CLIPProcessor.from_pretrained(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_only,
        use_fast=False,
    )
    model = (
        CLIPModel.from_pretrained(
            source,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_only,
        )
        .eval()
        .requires_grad_(False)
        .to(torch_device)
    )

    def _pool(out: object) -> torch.Tensor:
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    texts = [r["tweet_text"] for r in rows]
    text_chunks: list[np.ndarray] = []
    for start in range(0, len(texts), text_batch_size):
        inp = processor(
            text=texts[start : start + text_batch_size],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inp = {k: v.to(torch_device) for k, v in inp.items()}
        with torch.inference_mode(), torch.autocast(
            device_type=torch_device.type,
            dtype=torch.float16,
            enabled=torch_device.type == "cuda",
        ):
            feat = F.normalize(_pool(model.get_text_features(**inp)).float(), p=2, dim=-1)
        text_chunks.append(feat.cpu().numpy().astype(np.float32, copy=False))
    text_arr = np.concatenate(text_chunks, axis=0)

    image_chunks: list[np.ndarray] = []
    for start in range(0, len(rows), image_batch_size):
        imgs: list[Image.Image] = []
        try:
            for r in rows[start : start + image_batch_size]:
                with Image.open(data_dir / r["image_relpath"]) as im:
                    imgs.append(im.convert("RGB"))
            inp = processor(images=imgs, return_tensors="pt")
            inp = {k: v.to(torch_device) for k, v in inp.items()}
            with torch.inference_mode(), torch.autocast(
                device_type=torch_device.type,
                dtype=torch.float16,
                enabled=torch_device.type == "cuda",
            ):
                feat = F.normalize(_pool(model.get_image_features(**inp)).float(), p=2, dim=-1)
            image_chunks.append(feat.cpu().numpy().astype(np.float32, copy=False))
        finally:
            for im in imgs:
                im.close()
    image_arr = np.concatenate(image_chunks, axis=0)

    feat_dir.mkdir(parents=True, exist_ok=True)
    with (feat_dir / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "event_name", "tweet_id", "image_id", "image_relpath"],
            lineterminator="\n",
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: r[k] for k in ("sample_id", "event_name", "tweet_id", "image_id", "image_relpath")}
            )
    np.save(feat_dir / "text_features.npy", text_arr, allow_pickle=False)
    np.save(feat_dir / "image_features.npy", image_arr, allow_pickle=False)
    load_frozen_feature_table(
        data_dir / "manifest.tsv",
        feat_dir,
        expected_dimension=int(fe_cfg["dimension"]),
    )


def train_and_predict_mvsa(
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    device: str = "auto",
    use_reported_epochs: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Select epochs on Val (or use reported epochs) and refit 3 seeds on Train+Val."""
    data_dir = work_dir / "data"
    feat_dir = work_dir / "features"
    table = load_frozen_feature_table(
        data_dir / "manifest.tsv",
        feat_dir,
        expected_dimension=int(config["feature_extractor"]["dimension"]),
    )
    frame = table.manifest
    if frame.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("Duplicate-group leakage across MVSA splits")

    torch_device = resolve_device(device)

    def make_split(split_names: Sequence[str]) -> TensorSplit:
        idx = np.flatnonzero(frame["split"].isin(split_names).to_numpy())
        return TensorSplit(
            text=torch.tensor(table.text[idx], device=torch_device),
            image=torch.tensor(table.image[idx], device=torch_device),
            y_text=torch.tensor(
                frame.iloc[idx]["label_text_id"].to_numpy(dtype=np.int64),
                dtype=torch.long,
                device=torch_device,
            ),
            y_image=torch.tensor(
                frame.iloc[idx]["label_image_id"].to_numpy(dtype=np.int64),
                dtype=torch.long,
                device=torch_device,
            ),
            event_index=torch.zeros(len(idx), dtype=torch.long, device=torch_device),
        )

    opt_cfg = config["optimizer"]
    settings = FitSettings(
        learning_rate=float(opt_cfg["learning_rate"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        betas=tuple(float(x) for x in opt_cfg["betas"]),
        epsilon=float(opt_cfg["epsilon"]),
        gradient_clip=float(opt_cfg["gradient_clip"]),
    )
    k = len(config["labels"])
    dim = int(config["feature_extractor"]["dimension"])

    def build(method: str, seed: int) -> torch.nn.Module:
        set_deterministic_seed(seed)
        return build_model(
            method,
            dim,
            dim,
            k,
            hidden_dim=int(config["hidden_dim"]),
            dropout=float(config["dropout"]),
        ).to(torch_device, dtype=torch.float32)

    sel_path = work_dir / "selection.json"
    if use_reported_epochs:
        selection = {
            "seed": int(config["selection"]["seed"]),
            "methods": {
                m: {"selected_epoch": int(config["selected_epochs"][m])}
                for m in config["methods"]
            },
        }
    elif sel_path.is_file() and not overwrite:
        selection = json.loads(sel_path.read_text(encoding="utf-8"))
    else:
        train_split = make_split(["train"])
        val_split = make_split(["val"])
        sel_seed = int(config["selection"]["seed"])
        tie = float(config["selection"]["nll_tie"])
        methods_sel: dict[str, Any] = {}
        for method in config["methods"]:
            cand_key = "q0_candidates" if method == "q0" else "head_candidates"
            candidates = [int(x) for x in config["selection"][cand_key]]
            model = build(method, sel_seed)
            traj = fit_checkpoints(
                model,
                train_split,
                method=method,
                expected_events=(0,),
                checkpoint_epochs=candidates,
                settings=settings,
            )
            scores: dict[int, float] = {}
            val_yt = val_split.y_text.cpu().numpy()
            val_yv = val_split.y_image.cpu().numpy()
            for ep in candidates:
                model.load_state_dict(traj.checkpoints[ep], strict=True)
                model.eval()
                with torch.inference_mode():
                    logs = canonicalize_joint_log_probs(
                        model(val_split.text, val_split.image)["joint_log_probs"]
                        .cpu()
                        .numpy()
                    )
                scores[ep] = float(-logs[np.arange(len(logs)), val_yt, val_yv].mean())
            best = min(scores.values())
            chosen_ep = min(ep for ep, val in scores.items() if val - best < tie)
            methods_sel[method] = {
                "selected_epoch": chosen_ep,
                "validation_joint_nll": {str(ep): val for ep, val in scores.items()},
            }
            print(f"[select] {method}: selected_epoch={chosen_ep}", flush=True)
        selection = {"seed": sel_seed, "methods": methods_sel}
        _write_json(sel_path, selection)

    trainval_split = make_split(["train", "val"])
    test_idx = np.flatnonzero(frame["split"].eq("test").to_numpy())
    test_ids = frame.iloc[test_idx]["sample_id"].astype(str).to_numpy()
    test_text = torch.tensor(table.text[test_idx], device=torch_device)
    test_image = torch.tensor(table.image[test_idx], device=torch_device)

    pred_dir = work_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for seed in config["refit_seeds"]:
        for method in config["methods"]:
            pred_path = pred_dir / f"{method}-seed{seed}.npz"
            if pred_path.is_file() and not overwrite:
                continue
            ep = int(selection["methods"][method]["selected_epoch"])
            model = build(method, int(seed))
            fitted = fit_checkpoints(
                model,
                trainval_split,
                method=method,
                expected_events=(0,),
                checkpoint_epochs=(ep,),
                settings=settings,
            )
            model.load_state_dict(fitted.checkpoints[ep], strict=True)
            model.eval()
            with torch.inference_mode():
                logs = canonicalize_joint_log_probs(
                    model(test_text, test_image)["joint_log_probs"].cpu().numpy()
                )
            np.savez_compressed(pred_path, sample_id=test_ids, joint_log_probs=logs)
            print(f"[refit] saved {pred_path.name} (epoch={ep})", flush=True)
    return selection


def _row_loss_coordinates(logs: np.ndarray, yt: np.ndarray, yv: np.ndarray) -> np.ndarray:
    rows = np.arange(len(logs))
    joint = -logs[rows, yt, yv]
    agreement = yt == yv
    diagonal = np.eye(logs.shape[1], dtype=bool)

    def _logsum(vals: np.ndarray) -> np.ndarray:
        mx = vals.max(axis=1)
        return mx + np.log(np.exp(vals - mx[:, None]).sum(axis=1))

    relation = -np.where(agreement, _logsum(logs[:, diagonal]), _logsum(logs[:, ~diagonal]))
    conditional = joint - relation
    if np.max(np.abs(joint - relation - conditional)) > 1e-10:
        raise ValueError("Exact per-row NLL decomposition check failed")
    return np.stack((joint, relation, conditional), axis=1)


def paired_group_bootstrap(
    difference: np.ndarray,
    group_ids: np.ndarray,
    agreement: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """2,000-draw paired duplicate-group cluster bootstrap using ratio-of-sums."""
    groups = sorted(set(group_ids.tolist()))
    masks = (np.ones(len(group_ids), dtype=bool), agreement, ~agreement)
    sums = np.zeros((len(groups), 3, 3), dtype=np.float64)
    counts = np.zeros((len(groups), 3), dtype=np.int64)
    for g_idx, gid in enumerate(groups):
        g_mask = group_ids == gid
        for p_idx, p_mask in enumerate(masks):
            sel = g_mask & p_mask
            sums[g_idx, p_idx] = difference[sel].sum(axis=0)
            counts[g_idx, p_idx] = sel.sum()

    rng = np.random.default_rng(seed)
    draws = np.full((replicates, 3, 3), np.nan, dtype=np.float64)
    for r_idx in range(replicates):
        pick = rng.integers(0, len(groups), size=len(groups))
        denom = counts[pick].sum(axis=0)
        good = denom > 0
        draws[r_idx, good] = sums[pick].sum(axis=0)[good] / denom[good, None]

    populations: dict[str, Any] = {}
    for p_idx, pop_name in enumerate(("full", "natural_agreement", "natural_disagreement")):
        valid = np.isfinite(draws[:, p_idx]).all(axis=1)
        populations[pop_name] = {"valid_replicates": int(valid.sum()), "metrics": {}}
        for c_idx, coord_name in enumerate(
            ("joint_nll", "relation_mass_nll", "conditional_pair_nll")
        ):
            ci = np.quantile(draws[valid, p_idx, c_idx], [0.025, 0.975]).tolist()
            populations[pop_name]["metrics"][coord_name] = {
                "direct_minus_q0": float(difference[masks[p_idx], c_idx].mean()),
                "ci95_percentile": ci,
            }
    return {
        "unit": "duplicate_group",
        "groups": len(groups),
        "replicates": replicates,
        "seed": seed,
        "seeds_are_not_independent_units": True,
        "populations": populations,
    }


def _mean_metric_tree(values: list[Any]) -> Any:
    if isinstance(values[0], dict):
        return {k: _mean_metric_tree([v[k] for v in values]) for k in values[0]}
    if isinstance(values[0], list):
        return [_mean_metric_tree([v[i] for v in values]) for i in range(len(values[0]))]
    if isinstance(values[0], (int, float)):
        return sum(values) / len(values)
    if all(v == values[0] for v in values):
        return values[0]
    raise ValueError("Cannot average mismatched non-numeric fields")


def score_mvsa_predictions(
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Score the 6 MVSA-Single test prediction files and run duplicate-group bootstrap."""
    all_rows = _read_tsv(work_dir / "data" / "manifest.tsv")
    test_rows = [r for r in all_rows if r["split"] == "test"]
    ids = [r["sample_id"] for r in test_rows]
    yt = np.array([int(r["label_text_id"]) for r in test_rows], dtype=np.int64)
    yv = np.array([int(r["label_image_id"]) for r in test_rows], dtype=np.int64)
    k = len(config["labels"])

    cells: list[dict[str, Any]] = []
    coordinates: dict[str, list[np.ndarray]] = {m: [] for m in config["methods"]}
    for seed in config["refit_seeds"]:
        for method in config["methods"]:
            pred_path = work_dir / "predictions" / f"{method}-seed{seed}.npz"
            with np.load(pred_path, allow_pickle=False) as z:
                if z["sample_id"].tolist() != ids or z["joint_log_probs"].shape != (len(ids), k, k):
                    raise ValueError(f"Test sample/shape mismatch in {pred_path}")
                logs = z["joint_log_probs"]
            metrics = score_native_joint_log_probabilities(logs, yt, yv)
            cells.append({"method": method, "seed": int(seed), "metrics": metrics})
            coordinates[method].append(_row_loss_coordinates(logs, yt, yv))

    means = {
        method: _mean_metric_tree([c["metrics"] for c in cells if c["method"] == method])
        for method in config["methods"]
    }
    diffs = {
        pop: (
            means["direct_joint_natural_erm"]["populations"][pop]["joint_nll"]
            - means["q0"]["populations"][pop]["joint_nll"]
        )
        for pop in ("full", "natural_agreement", "natural_disagreement")
    }

    def _winner(val: float) -> str:
        if abs(val) < RANK_TIE_TOLERANCE:
            return "tie"
        return "q0" if val > 0 else "direct_joint_natural_erm"

    ranking = {
        "tie_tolerance_nats": RANK_TIE_TOLERANCE,
        "direct_minus_q0_joint_nll": diffs,
        "full_winner": _winner(diffs["full"]),
        "agreement_winner": _winner(diffs["natural_agreement"]),
    }
    ranking["full_vs_agreement_reversal"] = (
        ranking["full_winner"] != "tie"
        and ranking["agreement_winner"] != "tie"
        and ranking["full_winner"] != ranking["agreement_winner"]
    )

    pair_diff = np.mean(coordinates["direct_joint_natural_erm"], axis=0) - np.mean(
        coordinates["q0"], axis=0
    )
    boot_cfg = config["bootstrap"]
    bootstrap = paired_group_bootstrap(
        pair_diff,
        np.array([r["group_id"] for r in test_rows]),
        yt == yv,
        replicates=int(boot_cfg["replicates"]),
        seed=int(boot_cfg["seed"]),
    )

    split_rows = {
        sp: sum(r["split"] == sp for r in all_rows)
        for sp in ("train", "val", "test")
    }
    result = {
        "dataset": str(config["dataset"]),
        "labels": list(config["labels"]),
        "total_rows": len(all_rows),
        "total_groups": len({r["group_id"] for r in all_rows}),
        "split_rows": split_rows,
        "test_rows": len(ids),
        "test_groups": len({r["group_id"] for r in test_rows}),
        "test_agreement_rows": int((yt == yv).sum()),
        "test_disagreement_rows": int((yt != yv).sum()),
        "label_pair_counts_text_rows_image_columns": np.bincount(
            yt * k + yv, minlength=k * k
        )
        .reshape(k, k)
        .tolist(),
        "cells": cells,
        "mean_of_seed_metrics_not_ensemble": means,
        "ranking": ranking,
        "paired_group_bootstrap": bootstrap,
    }
    dest = output_path or (work_dir / "scores.json")
    _write_json(dest, result)
    return result


__all__ = [
    "extract_mvsa_clip_features",
    "grouped_duplicate_split",
    "normalize_mvsa_text",
    "paired_group_bootstrap",
    "phash64",
    "prepare_mvsa_archive",
    "score_mvsa_predictions",
    "train_and_predict_mvsa",
]
