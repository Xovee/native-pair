"""Zero-shot Qwen3-VL-8B-Instruct native-pair log-likelihood evaluation.

Protocol summary (Section 5.4 and Technical Appendix Section D.2):
- Modality-isolated marginals score the five single-token class letters ``" A"``
  .. ``" E"`` after ``Text:`` (text only) or ``Image:`` (image only).
- Joint prompting scores all 25 exact two-line continuations
  ``" <A-E>\\nImage: <A-E>"`` after ``Text:``, including the fixed connector
  tokens ``"\\nImage:"``, via five-way KV-cache branching in FP32 (``TF32=False``).
- Five cyclic rotations of the ``A..E`` class assignment de-bias letter priors.
  The primary comparison contrasts the five-mapping mean joint forecast
  ``mean_m q^(m)`` against the outer product of the five-mapping mean marginals
  ``(mean_m p_t^(m)) x (mean_m p_v^(m))``.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def build_qwen_prompt(
    mode: str,
    tweet_text: str,
    permutation: Sequence[int],
    *,
    codes: Sequence[str],
    class_descriptions: Sequence[str],
) -> str:
    """Construct the exact text-only, image-only, or joint prompt for one A-E rotation."""
    taxonomy = "\n".join(
        f"{code}: {class_descriptions[permutation[idx]]}"
        for idx, code in enumerate(codes)
    )
    header = (
        "Assign humanitarian information labels to a social-media disaster post. "
        f"Use these five classes:\n{taxonomy}\n"
    )
    if mode == "text":
        return (
            header
            + 'Use only the tweet text. Return one line beginning with "Text:", '
            "followed by one space and its class letter. Do not explain.\n"
            f"Tweet text:\n{tweet_text}"
        )
    if mode == "image":
        return (
            header
            + 'Use only the attached image. Return one line beginning with "Image:", '
            "followed by one space and its class letter. Do not explain."
        )
    if mode == "joint":
        return (
            header
            + "Assign one label to the tweet text and one label to the attached image, "
            "based on the evidence in each modality. The labels may be the same or "
            'different. Return exactly two lines. The first begins with "Text:", '
            "followed by one space and the text class letter. The second begins with "
            '"Image:", followed by one space and the image class letter. Do not explain.\n'
            f"Tweet text:\n{tweet_text}"
        )
    raise ValueError(f"Unknown prompt mode: {mode!r}")


def load_qwen_manifest(manifest_path: Path, config: Mapping[str, Any]) -> pd.DataFrame:
    """Load and validate the 17,912-post Humanitarian-5 manifest."""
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
    expected_rows = int(config["expected_rows"])
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(frame)}")
    frame = frame.copy().reset_index(drop=True)
    if "row_index" not in frame.columns:
        frame["row_index"] = np.arange(len(frame), dtype=np.int64)
    else:
        frame["row_index"] = frame["row_index"].astype(np.int64)
        if not np.array_equal(frame["row_index"].to_numpy(), np.arange(len(frame))):
            raise ValueError("Manifest row_index must equal 0..N-1")
    counts = [
        int(frame["event_name"].eq(ev).sum()) for ev in config["events"]
    ]
    if counts != list(config["expected_event_counts"]):
        raise ValueError(
            f"Event counts {counts} differ from configured {config['expected_event_counts']}"
        )
    return frame


def _load_rgb_image(row: Mapping[str, Any], image_root: Path) -> Image.Image:
    rel = str(row["image_relpath"]).replace("\\", "/")
    raw_bytes = (image_root / rel).read_bytes()
    expected_sha = str(row.get("image_sha256", ""))
    if expected_sha and _sha256_bytes(raw_bytes) != expected_sha:
        raise ValueError(f"Image SHA-256 mismatch for sample {row['sample_id']}")
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return img.convert("RGB")


class Qwen3VLNativePairEvaluator:
    """FP32 typed-prefix native-pair probability evaluator for Qwen3-VL-8B-Instruct."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        device: str = "cuda:0",
        model_path: Path | None = None,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        self.config = config
        self.device = torch.device(device)
        self.codes = list(config["codes"])
        self.descriptions = list(config["class_descriptions"])
        self.rotations = [list(r) for r in config["rotations"]]
        self.k = len(self.codes)

        source = str(model_path) if model_path is not None else str(config["model_id"])
        revision = None if model_path is not None else str(config["revision"])
        local_only = True if model_path is not None else local_files_only

        min_px = int(config["min_pixels"])
        max_px = int(config["max_pixels"])
        self.processor = AutoProcessor.from_pretrained(
            source,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_only,
            use_fast=False,
            min_pixels=min_px,
            max_pixels=max_px,
            size={"shortest_edge": min_px, "longest_edge": max_px},
        )
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"

        encoded_codes = [
            self.tokenizer.encode(" " + c, add_special_tokens=False) for c in self.codes
        ]
        if not all(len(tokens) == 1 for tokens in encoded_codes):
            raise RuntimeError(f"Class letters must be single tokens: {encoded_codes}")
        self.code_token_ids = [tokens[0] for tokens in encoded_codes]
        self.connector_token_ids = self.tokenizer.encode(
            "\nImage:", add_special_tokens=False
        )

        self.candidates: list[list[int]] = []
        for i, a in enumerate(self.codes):
            for j, b in enumerate(self.codes):
                tokens = self.tokenizer.encode(
                    f" {a}\nImage: {b}", add_special_tokens=False
                )
                expected = (
                    [self.code_token_ids[i]]
                    + self.connector_token_ids
                    + [self.code_token_ids[j]]
                )
                if tokens != expected:
                    raise RuntimeError(
                        f"Joint answer tokenization mismatch for ({a}, {b}): {tokens}"
                    )
                self.candidates.append(tokens)
        if len(set(map(len, self.candidates))) != 1:
            raise RuntimeError("All 25 joint candidate token sequences must have equal length")

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            source,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_only,
            dtype=torch.float32,
            attn_implementation="sdpa",
            device_map={"": str(self.device)},
            low_cpu_mem_usage=True,
        ).eval()
        self.code_ids_tensor = torch.tensor(self.code_token_ids, device=self.device)
        self.connector_ids_tensor = torch.tensor(
            self.connector_token_ids, device=self.device
        )

    def _prepare_single_inputs(
        self,
        mode: str,
        row: Mapping[str, Any],
        image: Image.Image,
        permutation: Sequence[int],
    ) -> dict[str, Any]:
        content: list[dict[str, str]] = [] if mode == "text" else [{"type": "image"}]
        instruction = build_qwen_prompt(
            mode,
            str(row["tweet_text"]) if mode != "image" else "",
            permutation,
            codes=self.codes,
            class_descriptions=self.descriptions,
        )
        content.append({"type": "text", "text": instruction})
        prefix = "Image:" if mode == "image" else "Text:"
        chat_text = (
            self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + prefix
        )
        kwargs: dict[str, Any] = {"text": [chat_text], "return_tensors": "pt"}
        if mode != "text":
            kwargs["images"] = [image]
        inputs = self.processor(**kwargs).to(self.device)
        if inputs["input_ids"].shape[1] > int(self.config["max_input_tokens"]):
            raise ValueError("Prompt exceeds configured max_input_tokens")
        plain = self.tokenizer.encode(chat_text, add_special_tokens=False)
        for code, tok in zip(self.codes, self.code_token_ids):
            if self.tokenizer.encode(chat_text + " " + code, add_special_tokens=False) != plain + [tok]:
                raise RuntimeError("Boundary BPE merge altered class-letter token")
        return inputs

    @torch.inference_mode()
    def _predict_marginal(
        self,
        mode: str,
        row: Mapping[str, Any],
        image: Image.Image,
        permutation: Sequence[int],
    ) -> tuple[np.ndarray, float]:
        inputs = self._prepare_single_inputs(mode, row, image, permutation)
        out = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)[
            self.code_ids_tensor
        ].double()
        probs = torch.softmax(logp, dim=-1).cpu().numpy()
        mapped = np.empty(self.k, dtype=np.float64)
        mapped[np.array(permutation)] = probs
        coverage = float(torch.logsumexp(logp, dim=0).exp())
        return mapped, coverage

    def _compare_scores(self, a: torch.Tensor, b: torch.Tensor, label: str) -> dict[str, Any]:
        dp = float((torch.softmax(a.flatten(), 0) - torch.softmax(b.flatten(), 0)).abs().max())
        dl = float((a - b).abs().max())
        passed = (
            dp <= float(self.config["probability_tolerance"])
            and dl <= float(self.config["log_likelihood_tolerance"])
        )
        record = {
            "check": label,
            "max_probability_difference": dp,
            "max_candidate_log_likelihood_difference": dl,
            "passed": passed,
        }
        if not passed:
            raise RuntimeError(f"Preflight numerical check failed: {json.dumps(record)}")
        return record

    @torch.inference_mode()
    def _predict_joint(
        self,
        row: Mapping[str, Any],
        image: Image.Image,
        permutation: Sequence[int],
        *,
        validate: bool = False,
        brute: bool = False,
    ) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
        k = self.k
        inputs = self._prepare_single_inputs("joint", row, image, permutation)
        out = self.model(**inputs, use_cache=True, return_dict=True, logits_to_keep=1)
        first = torch.log_softmax(out.logits[0, -1].float(), dim=-1)[
            self.code_ids_tensor
        ].double()
        cache = out.past_key_values
        cache.batch_repeat_interleave(k)

        suffix = torch.cat(
            [
                self.code_ids_tensor[:, None],
                self.connector_ids_tensor[None, :].expand(k, -1),
            ],
            dim=1,
        )
        length = suffix.shape[1]
        mask = torch.cat(
            [
                inputs["attention_mask"].repeat_interleave(k, dim=0),
                torch.ones(
                    (k, length),
                    device=self.device,
                    dtype=inputs["attention_mask"].dtype,
                ),
            ],
            dim=1,
        )
        branch = self.model(
            input_ids=suffix,
            attention_mask=mask,
            past_key_values=cache,
            cache_position=torch.arange(
                inputs["input_ids"].shape[1],
                inputs["input_ids"].shape[1] + length,
                device=self.device,
            ),
            use_cache=True,
            return_dict=True,
            logits_to_keep=0,
        )
        logs = torch.log_softmax(branch.logits.float(), dim=-1)
        connector = (
            logs[:, :-1]
            .gather(-1, self.connector_ids_tensor[None, :, None].expand(k, -1, 1))
            .squeeze(-1)
            .double()
            .sum(-1)
        )
        second = logs[:, -1, self.code_ids_tensor].double()
        scores = first[:, None] + connector[:, None] + second
        probs = torch.softmax(scores.flatten(), dim=0).reshape(k, k).cpu().numpy()

        checks: list[dict[str, Any]] = []
        if validate:
            refs = []
            for idx in range(k):
                full = dict(inputs)
                full["input_ids"] = torch.cat(
                    [inputs["input_ids"], suffix[idx : idx + 1]], dim=1
                )
                full["attention_mask"] = torch.cat(
                    [
                        inputs["attention_mask"],
                        torch.ones(
                            (1, length),
                            device=self.device,
                            dtype=inputs["attention_mask"].dtype,
                        ),
                    ],
                    dim=1,
                )
                ref_out = self.model(
                    **full, use_cache=False, return_dict=True, logits_to_keep=length
                )
                lp = torch.log_softmax(ref_out.logits[0].float(), dim=-1)
                bridge = (
                    lp[:-1]
                    .gather(-1, self.connector_ids_tensor[:, None])
                    .squeeze(-1)
                    .double()
                    .sum()
                )
                refs.append(first[idx] + bridge + lp[-1, self.code_ids_tensor].double())
            checks.append(
                self._compare_scores(
                    scores, torch.stack(refs), "cached versus five full prefills"
                )
            )
        if brute:
            raw_scores = []
            for tokens in self.candidates:
                full = dict(inputs)
                target = torch.tensor(tokens, device=self.device)
                full["input_ids"] = torch.cat(
                    [inputs["input_ids"], target[None, :-1]], dim=1
                )
                full["attention_mask"] = torch.cat(
                    [
                        inputs["attention_mask"],
                        torch.ones(
                            (1, len(tokens) - 1),
                            device=self.device,
                            dtype=inputs["attention_mask"].dtype,
                        ),
                    ],
                    dim=1,
                )
                ref_out = self.model(
                    **full,
                    use_cache=False,
                    return_dict=True,
                    logits_to_keep=len(tokens),
                )
                lp = torch.log_softmax(ref_out.logits[0].float(), dim=-1)
                raw_scores.append(
                    lp.gather(-1, target[:, None]).squeeze(-1).double().sum()
                )
            checks.append(
                self._compare_scores(
                    scores,
                    torch.stack(raw_scores).reshape(k, k),
                    "cached versus 25 complete candidate-prefix scores",
                )
            )

        mapped = np.empty((k, k), dtype=np.float64)
        mapped[np.ix_(permutation, permutation)] = probs
        coverage = float(torch.logsumexp(scores.flatten(), dim=0).exp())
        return mapped, coverage, checks

    def predict_one_rotation(
        self,
        row: Mapping[str, Any],
        image: Image.Image,
        permutation: Sequence[int],
        *,
        validate: bool = False,
        brute: bool = False,
    ) -> dict[str, Any]:
        """Evaluate ``p_text``, ``p_image``, and ``q_joint`` for one label rotation."""
        pt, ct = self._predict_marginal("text", row, image, permutation)
        pi, ci = self._predict_marginal("image", row, image, permutation)
        qj, cj, checks = self._predict_joint(
            row, image, permutation, validate=validate, brute=brute
        )
        for arr in (pt, pi, qj):
            if not np.isfinite(arr).all() or not (arr > 0).all() or abs(arr.sum() - 1.0) > 1e-10:
                raise FloatingPointError("Invalid probability output from Qwen3-VL")
        return {
            "p_text": pt,
            "p_image": pi,
            "q_joint": qj,
            "coverage": np.array([ct, ci, cj], dtype=np.float64),
            "checks": checks,
        }

    def predict_all_rotations_sequential(
        self,
        row: Mapping[str, Any],
        image: Image.Image,
    ) -> dict[str, np.ndarray]:
        """Evaluate all five cyclic rotations sequentially (exact unpadded path)."""
        pieces = [
            self.predict_one_rotation(row, image, perm) for perm in self.rotations
        ]
        return {
            key: np.stack([item[key] for item in pieces], axis=0)
            for key in ("p_text", "p_image", "q_joint", "coverage")
        }


def run_qwen3vl_preflight(
    evaluator: Qwen3VLNativePairEvaluator,
    manifest: pd.DataFrame,
    *,
    image_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Verify KV-cache branching against full prefills and 25 uncached continuations."""
    pilot_indices = list(evaluator.config.get("pilot_excluded_row_indices", []))
    probe_count = int(evaluator.config.get("probe_rows", 16))
    if pilot_indices:
        picks = [
            int(pilot_indices[i])
            for i in np.linspace(0, len(pilot_indices) - 1, probe_count, dtype=int)
        ]
    else:
        picks = [
            int(i)
            for i in np.linspace(0, len(manifest) - 1, probe_count, dtype=int)
        ]

    checks: list[dict[str, Any]] = []
    timings: list[float] = []
    for pos, row_idx in enumerate(picks):
        row = manifest.iloc[row_idx].to_dict()
        image = _load_rgb_image(row, image_root)
        if evaluator.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for m_idx, perm in enumerate(evaluator.rotations):
            res = evaluator.predict_one_rotation(
                row,
                image,
                perm,
                validate=(pos == 0 or (pos in (1, len(picks) - 1) and m_idx == 0)),
                brute=(pos == 0 and m_idx == 0),
            )
            checks.extend(
                {"row_index": row_idx, "mapping": m_idx, **c} for c in res["checks"]
            )
        if evaluator.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if pos not in (0, 1, len(picks) - 1):
            timings.append(elapsed)
        print(f"[preflight] {pos + 1}/{len(picks)} row={row_idx} ({elapsed:.2f}s)", flush=True)

    max_ll_diff = max(
        (float(c["max_candidate_log_likelihood_difference"]) for c in checks),
        default=0.0,
    )
    report = {
        "probe_rows": len(picks),
        "mappings_per_row": len(evaluator.rotations),
        "all_checks_passed": all(bool(c["passed"]) for c in checks),
        "max_candidate_log_likelihood_difference": max_ll_diff,
        "mean_seconds_per_post": float(np.mean(timings)) if timings else None,
        "checks": checks,
    }
    _write_json(output_dir / "preflight_report.json", report)
    return report


def run_qwen3vl_inference(
    evaluator: Qwen3VLNativePairEvaluator,
    manifest: pd.DataFrame,
    *,
    image_root: Path,
    output_dir: Path,
) -> None:
    """Run resumable chunked 5-rotation inference across all 17,912 posts."""
    chunk_size = int(evaluator.config["chunk_size"])
    chunk_dir = output_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    n_rows = len(manifest)

    for first in range(0, n_rows, chunk_size):
        last = min(n_rows, first + chunk_size)
        dest = chunk_dir / f"{first:05d}-{last:05d}.npz"
        if dest.is_file():
            with np.load(dest, allow_pickle=False) as existing:
                if np.array_equal(existing["row_index"], np.arange(first, last)):
                    continue
        pt_list, pi_list, qj_list, cov_list = [], [], [], []
        t0 = time.perf_counter()
        for idx in range(first, last):
            row = manifest.iloc[idx].to_dict()
            image = _load_rgb_image(row, image_root)
            pred = evaluator.predict_all_rotations_sequential(row, image)
            pt_list.append(pred["p_text"])
            pi_list.append(pred["p_image"])
            qj_list.append(pred["q_joint"])
            cov_list.append(pred["coverage"])
        tmp = dest.with_suffix(".npz.tmp")
        np.savez_compressed(
            tmp,
            row_index=np.arange(first, last, dtype=np.int64),
            p_text=np.asarray(pt_list, dtype=np.float64),
            p_image=np.asarray(pi_list, dtype=np.float64),
            q_joint=np.asarray(qj_list, dtype=np.float64),
            coverage=np.asarray(cov_list, dtype=np.float64),
        )
        tmp.replace(dest)
        print(
            f"[predict] saved chunk {dest.name} ({last}/{n_rows} posts, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )


def _fixed_25_macro_f1(truth_pair: np.ndarray, pred_pair: np.ndarray) -> float:
    matrix = np.bincount(truth_pair * 25 + pred_pair, minlength=625).reshape(25, 25)
    tp = np.diag(matrix)
    denom = matrix.sum(0) + matrix.sum(1)
    return float(
        np.divide(2.0 * tp, denom, out=np.zeros(25, dtype=float), where=denom > 0).mean()
    )


def _loss_arrays(q: np.ndarray, yt: np.ndarray, yv: np.ndarray) -> dict[str, np.ndarray]:
    diag = np.eye(5, dtype=bool)
    agreement = yt == yv
    agree_mass = q[:, diag].sum(1)
    disagree_mass = q[:, ~diag].sum(1)
    prob = q[np.arange(len(q)), yt, yv]
    mass = np.where(agreement, agree_mass, disagree_mass)
    if not ((prob > 0).all() and (mass > 0).all()):
        raise FloatingPointError("Non-positive Qwen3-VL forecast probability")
    nll = -np.log(prob)
    relation = -np.log(mass)
    conditional = nll - relation
    return {
        "joint_nll": nll,
        "relation_mass_nll": relation,
        "conditional_nll": conditional,
        "predicted_agreement_mass": agree_mass,
        "argmax": q.reshape(-1, 25).argmax(1),
    }


def _summarize_qwen_pair(
    q_ind: np.ndarray,
    q_joint: np.ndarray,
    yt: np.ndarray,
    yv: np.ndarray,
    event_ids: np.ndarray,
    events: Sequence[str],
    boot_draws: np.ndarray,
    *,
    keep: np.ndarray | None = None,
    ordering_tolerance: float = 0.003,
) -> dict[str, Any]:
    keep_mask = np.ones(len(yt), dtype=bool) if keep is None else keep
    arrays = {
        "independent": _loss_arrays(q_ind, yt, yv),
        "joint": _loss_arrays(q_joint, yt, yv),
    }
    strata = {
        "full": np.ones(len(yt), dtype=bool),
        "agreement": yt == yv,
        "disagreement": yt != yv,
    }
    by_event: dict[str, Any] = {}
    for e_idx, event in enumerate(events):
        by_event[event] = {}
        for group, mask in strata.items():
            use = keep_mask & (event_ids == e_idx) & mask
            if not use.any():
                raise ValueError(f"Empty Qwen evaluation stratum: {event}/{group}")
            item: dict[str, Any] = {"n": int(use.sum())}
            for method, arr in arrays.items():
                item[method] = {
                    key: float(arr[key][use].mean())
                    for key in (
                        "joint_nll",
                        "relation_mass_nll",
                        "conditional_nll",
                        "predicted_agreement_mass",
                    )
                }
                item[method]["native_pair_macro_f1"] = _fixed_25_macro_f1(
                    (yt * 5 + yv)[use], arr["argmax"][use]
                )
            item["joint_minus_independent"] = {
                key: item["joint"][key] - item["independent"][key]
                for key in item["joint"]
            }
            by_event[event][group] = item

    means: dict[str, Any] = {}
    for group in strata:
        means[group] = {"total_n": sum(by_event[e][group]["n"] for e in events)}
        for method in ("independent", "joint", "joint_minus_independent"):
            means[group][method] = {
                key: float(np.mean([by_event[e][group][method][key] for e in events]))
                for key in by_event[events[0]][group][method]
            }
        delta = np.array(
            [by_event[e][group]["joint_minus_independent"]["joint_nll"] for e in events]
        )
        boot = delta[boot_draws].mean(1)
        means[group]["joint_nll_difference_event_bootstrap_95ci"] = np.quantile(
            boot, [0.025, 0.975]
        ).tolist()
        means[group]["events_joint_lower_nll"] = int((delta < -ordering_tolerance).sum())
        means[group]["events_joint_higher_nll"] = int((delta > ordering_tolerance).sum())
        means[group]["events_numerically_tied"] = int(
            (np.abs(delta) <= ordering_tolerance).sum()
        )

    pop_reversals: list[str] = []
    cond_reversals: list[str] = []
    for event in events:
        full_d = by_event[event]["full"]["joint_minus_independent"]["joint_nll"]
        agree_d = by_event[event]["agreement"]["joint_minus_independent"]["joint_nll"]
        cond_d = by_event[event]["agreement"]["joint_minus_independent"]["conditional_nll"]
        if (
            abs(full_d) > ordering_tolerance
            and abs(agree_d) > ordering_tolerance
            and full_d * agree_d < 0
        ):
            pop_reversals.append(event)
        if (
            abs(full_d) > ordering_tolerance
            and abs(cond_d) > ordering_tolerance
            and full_d * cond_d < 0
        ):
            cond_reversals.append(event)

    return {
        "equal_event_means": means,
        "by_event": by_event,
        "full_vs_agreement_joint_nll_ordering_changes": pop_reversals,
        "full_vs_conditioned_agreement_nll_ordering_changes": cond_reversals,
    }


def score_qwen3vl_predictions(
    manifest: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    chunk_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Assemble chunked Qwen3-VL predictions and compute primary & sensitivity summaries."""
    n = len(manifest)
    m_count = len(config["rotations"])
    chunk_size = int(config["chunk_size"])

    pt = np.empty((n, m_count, 5), dtype=np.float64)
    pi = np.empty((n, m_count, 5), dtype=np.float64)
    qj = np.empty((n, m_count, 5, 5), dtype=np.float64)
    coverage = np.empty((n, m_count, 3), dtype=np.float64)
    seen = np.zeros(n, dtype=np.int64)

    for first in range(0, n, chunk_size):
        last = min(n, first + chunk_size)
        path = chunk_dir / f"{first:05d}-{last:05d}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Qwen3-VL prediction chunk: {path}")
        with np.load(path, allow_pickle=False) as z:
            ids = z["row_index"]
            if not np.array_equal(ids, np.arange(first, last)):
                raise ValueError(f"Unexpected row_index range in {path}")
            seen[ids] += 1
            pt[ids] = z["p_text"]
            pi[ids] = z["p_image"]
            qj[ids] = z["q_joint"]
            coverage[ids] = z["coverage"]
    if not (seen == 1).all():
        raise ValueError("Prediction chunks do not cover every post exactly once")

    events = list(config["events"])
    event_to_id = {ev: idx for idx, ev in enumerate(events)}
    yt = manifest["label_text_id"].to_numpy(dtype=np.int64)
    yv = manifest["label_image_id"].to_numpy(dtype=np.int64)
    event_ids = manifest["event_name"].map(event_to_id).to_numpy(dtype=np.int64)

    mean_text = pt.mean(axis=1)
    mean_image = pi.mean(axis=1)
    independent = mean_text[:, :, None] * mean_image[:, None, :]
    joint = qj.mean(axis=1)

    rng = np.random.default_rng(int(config["bootstrap_seed"]))
    draws = rng.integers(
        0, len(events), size=(int(config["bootstrap_replicates"]), len(events))
    )
    tol = float(config["ordering_tolerance_nats"])

    result: dict[str, Any] = {
        "model": str(config["model_id"]),
        "revision": str(config["revision"]),
        "task": "Humanitarian-5",
        "n": n,
        "events": events,
        "mapping_count": m_count,
        "uncertainty_unit": "seven events, not mappings or individual posts",
        "ordering_tolerance_nats": tol,
        "primary_definition": {
            "independent": "outer product of mean text probability vector and mean image probability vector",
            "joint": "mean of five joint probability matrices in semantic coordinates",
        },
        "candidate_coverage": {
            name: {
                "min": float(coverage[:, :, idx].min()),
                "median": float(np.median(coverage[:, :, idx])),
            }
            for idx, name in enumerate(("text", "image", "joint"))
        },
        "primary": _summarize_qwen_pair(
            independent,
            joint,
            yt,
            yv,
            event_ids,
            events,
            draws,
            ordering_tolerance=tol,
        ),
        "by_mapping": {},
    }

    for m in range(m_count):
        single_ind = pt[:, m, :, None] * pi[:, m, None, :]
        result["by_mapping"][str(m)] = _summarize_qwen_pair(
            single_ind,
            qj[:, m],
            yt,
            yv,
            event_ids,
            events,
            draws,
            ordering_tolerance=tol,
        )

    pilot_indices = np.array(
        config.get("pilot_excluded_row_indices", []), dtype=np.int64
    )
    keep = np.ones(n, dtype=bool)
    if len(pilot_indices):
        keep[pilot_indices] = False
    result["excluding_128_development_rows"] = _summarize_qwen_pair(
        independent,
        joint,
        yt,
        yv,
        event_ids,
        events,
        draws,
        keep=keep,
        ordering_tolerance=tol,
    )

    result["mapping_sensitivity"] = {
        group: {
            "joint_nll_difference_min": min(
                result["by_mapping"][str(m)]["equal_event_means"][group][
                    "joint_minus_independent"
                ]["joint_nll"]
                for m in range(m_count)
            ),
            "joint_nll_difference_max": max(
                result["by_mapping"][str(m)]["equal_event_means"][group][
                    "joint_minus_independent"
                ]["joint_nll"]
                for m in range(m_count)
            ),
        }
        for group in ("full", "agreement", "disagreement")
    }
    _write_json(output_path, result)
    return result


__all__ = [
    "Qwen3VLNativePairEvaluator",
    "build_qwen_prompt",
    "load_qwen_manifest",
    "run_qwen3vl_inference",
    "run_qwen3vl_preflight",
    "score_qwen3vl_predictions",
]
