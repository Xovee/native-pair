#!/usr/bin/env python3
"""Fast (~5 s) CPU synthetic smoke test for the native-pair evaluation library.

This script requires no datasets and no GPU. It verifies:
1. Source-only checkpoint selection (earliest within 0.005 nats of optimum).
2. Forecast head construction, label-blind ``.npz`` artifact serialization, and
   round-trip validation.
3. Minimum-KL projection controls ``Q_M`` and ``Q_{M,tau}``, including exact
   recovery of ``q0`` on binary (2x2) tables.
4. Exact per-post log-loss accounting (``L_R^J = M_R + C_R``).
5. Exact 2^7 = 128 event-level sign-flip enumeration and Holm step-down adjustment.
6. Duplicate-group cluster bootstrap and 64-bit DCT perceptual hashing.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisis_pair.mvsa import paired_group_bootstrap, phash64  # noqa: E402
from crisis_pair.projection import (  # noqa: E402
    max_abs_probability_error,
    probabilities_to_log_probs,
    project_controls,
)
from crisis_pair.scoring import (  # noqa: E402
    holm_step_down,
    one_sided_exact_sign_flip,
    score_cell,
    score_native_joint_probabilities,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _fit_linear_softmax(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    class_count: int,
    epochs: int,
    learning_rate: float = 0.2,
) -> np.ndarray:
    design = np.column_stack([features, np.ones(features.shape[0])])
    weights = np.zeros((design.shape[1], class_count), dtype=np.float64)
    target = np.eye(class_count, dtype=np.float64)[labels]
    for _ in range(epochs):
        prob = _softmax(design @ weights)
        grad = design.T @ (prob - target) / design.shape[0]
        weights -= learning_rate * grad
    return weights


def _predict_linear(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    design = np.column_stack([features, np.ones(features.shape[0])])
    return _softmax(design @ weights)


def _nll(prob: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(-np.log(prob[np.arange(labels.size), labels])))


def _synthetic_event(seed: int, rows: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    text = rng.normal(size=(rows, 2))
    image = rng.normal(size=(rows, 2))
    y_text = (text[:, 0] + 0.25 * text[:, 1] > 0).astype(np.int64)
    y_image = (image[:, 0] - 0.25 * image[:, 1] > 0).astype(np.int64)
    return text, image, y_text, y_image


def _source_selection(
    events: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    candidates: tuple[int, ...] = (5, 25),
) -> tuple[int, dict[int, float]]:
    losses: dict[int, float] = {}
    for epochs in candidates:
        fold_losses = []
        for val_idx in range(len(events)):
            train = [ev for idx, ev in enumerate(events) if idx != val_idx]
            train_x = np.concatenate([np.column_stack([x[0], x[1]]) for x in train])
            train_y = np.concatenate([x[2] * 2 + x[3] for x in train])
            valid = events[val_idx]
            valid_x = np.column_stack([valid[0], valid[1]])
            valid_y = valid[2] * 2 + valid[3]
            weights = _fit_linear_softmax(train_x, train_y, class_count=4, epochs=epochs)
            fold_losses.append(_nll(_predict_linear(valid_x, weights), valid_y))
        losses[epochs] = float(np.mean(fold_losses))
    optimum = min(losses.values())
    selected = min(ep for ep in candidates if losses[ep] - optimum < 0.005)
    return selected, losses


def _validate_round_trip(path: Path, expected_rows: int) -> dict[str, object]:
    required = {"sample_ids", "q0", "cross", "direct", "rank8", "groupdro", "agreement_head"}
    with np.load(path, allow_pickle=False) as artifact:
        if set(artifact.files) != required:
            raise AssertionError(f"Artifact keys differ: {artifact.files}")
        if any("label" in key.lower() for key in artifact.files):
            raise AssertionError("Prediction artifact unexpectedly contains labels")
        sample_ids = np.asarray(artifact["sample_ids"])
        if sample_ids.shape != (expected_rows,) or len(set(sample_ids.tolist())) != expected_rows:
            raise AssertionError("Sample ID axis is invalid")
        for key in ("q0", "cross", "direct", "rank8", "groupdro"):
            prob = np.asarray(artifact[key], dtype=np.float64)
            if prob.shape != (expected_rows, 2, 2):
                raise AssertionError(f"{key} shape is invalid")
            if np.max(np.abs(prob.sum(axis=(1, 2)) - 1.0)) > 1e-12:
                raise AssertionError(f"{key} is not normalized")
        agreement = np.asarray(artifact["agreement_head"], dtype=np.float64)
        if agreement.shape != (expected_rows, 2) or np.max(np.abs(agreement.sum(axis=1) - 1.0)) > 1e-12:
            raise AssertionError("agreement_head is invalid")
    return {"file": path.name, "rows": expected_rows, "label_blind": True, "valid": True}


def main() -> None:
    sources = [_synthetic_event(11), _synthetic_event(29)]
    selected_epoch, selection_losses = _source_selection(sources)

    source_text = np.concatenate([ev[0] for ev in sources])
    source_image = np.concatenate([ev[1] for ev in sources])
    source_yt = np.concatenate([ev[2] for ev in sources])
    source_yv = np.concatenate([ev[3] for ev in sources])
    source_pair = source_yt * 2 + source_yv

    text_w = _fit_linear_softmax(source_text, source_yt, class_count=2, epochs=selected_epoch)
    image_w = _fit_linear_softmax(source_image, source_yv, class_count=2, epochs=selected_epoch)
    direct_w = _fit_linear_softmax(
        np.column_stack([source_text, source_image]),
        source_pair,
        class_count=4,
        epochs=selected_epoch,
    )

    target_text, target_image, target_yt, target_yv = _synthetic_event(101, rows=12)
    target_yv[0] = target_yt[0]
    target_yv[1] = 1 - target_yt[1]

    pt = _predict_linear(target_text, text_w)
    pv = _predict_linear(target_image, image_w)
    q0 = pt[:, :, None] * pv[:, None, :]
    direct = _predict_linear(np.column_stack([target_text, target_image]), direct_w).reshape(-1, 2, 2)

    controls = project_controls(
        probabilities_to_log_probs(direct, name="direct"),
        probabilities_to_log_probs(q0, name="q0"),
    )
    binary_recovery_error = max_abs_probability_error(
        controls.marginal_and_trace.joint_log_probs,
        probabilities_to_log_probs(q0, name="q0"),
    )
    if binary_recovery_error > 1e-6:
        raise AssertionError("Binary marginal-plus-trace projection did not recover q0")

    direct_metrics = score_native_joint_probabilities(direct, target_yt, target_yv)
    accounting_error = direct_metrics["max_abs_row_decomposition_error"]
    if accounting_error > 1e-10:
        raise AssertionError("Exact per-row relation accounting identity failed")

    # Verify exact 7-event sign-flip enumeration and Holm step-down.
    sign_test = one_sided_exact_sign_flip([0.2, 0.1, 0.3, 0.15, 0.25, 0.05, 0.18])
    if abs(sign_test["one_sided_p_value"] - 1.0 / 128.0) > 1e-15:
        raise AssertionError("Exact 7-event sign-flip p-value mismatch")
    holm = holm_step_down({"informative": 1.0 / 128.0, "humanitarian5": 1.0 / 128.0})
    if abs(holm["adjusted_p_values"]["informative"] - 2.0 / 128.0) > 1e-15:
        raise AssertionError("Holm step-down adjustment mismatch")

    # Verify duplicate-group bootstrap and 64-bit pHash on synthetic image bytes.
    buf = io.BytesIO()
    Image.fromarray(np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)).save(buf, format="PNG")
    hash_a = phash64(buf.getvalue())
    hash_b = phash64(buf.getvalue())
    if hash_a != hash_b:
        raise AssertionError("Deterministic 64-bit pHash check failed")

    synth_diff = np.column_stack(
        [
            np.linspace(-0.2, 0.2, 12),
            np.linspace(-0.15, 0.15, 12),
            np.linspace(-0.05, 0.05, 12),
        ]
    )
    group_ids = np.array([f"g{i // 2}" for i in range(12)])
    boot = paired_group_bootstrap(
        synth_diff, group_ids, target_yt == target_yv, replicates=100, seed=13
    )
    if boot["groups"] != 6:
        raise AssertionError("Group bootstrap cluster count mismatch")

    cross = q0.copy()
    rank8 = 0.5 * q0 + 0.5 * direct
    groupdro = 0.25 * q0 + 0.75 * direct
    diagonal = direct[:, np.arange(2), np.arange(2)]
    agreement_head = diagonal / diagonal.sum(axis=1, keepdims=True)
    artifact_arrays = {
        "q0": q0,
        "cross": cross,
        "direct": direct,
        "rank8": rank8,
        "groupdro": groupdro,
        "agreement_head": agreement_head,
    }

    with tempfile.TemporaryDirectory(prefix="crisis-pair-smoke-") as tmp_dir:
        artifact_path = Path(tmp_dir) / "seed_13.npz"
        np.savez_compressed(
            artifact_path,
            sample_ids=np.asarray([f"synthetic_{idx:02d}" for idx in range(12)]),
            **artifact_arrays,
        )
        artifact_check = _validate_round_trip(artifact_path, expected_rows=12)

    cell_metrics, population, _ = score_cell(
        task="informative",
        outer_event="california_wildfires",
        seed=13,
        probabilities=artifact_arrays,
        y_text=target_yt,
        y_image=target_yv,
    )
    summary = {
        "source_selection": {
            "candidate_equal_source_event_nll": selection_losses,
            "selected_epoch": selected_epoch,
        },
        "target_rows": population["full_row_count"],
        "target_agreement_rows": population["natural_agreement_row_count"],
        "target_disagreement_rows": population["natural_disagreement_row_count"],
        "marginal_projection_residual": controls.marginal_only.diagnostics.marginal_max_abs_probability_residual,
        "marginal_and_trace_projection_residual": max(
            controls.marginal_and_trace.diagnostics.marginal_max_abs_probability_residual,
            controls.marginal_and_trace.diagnostics.trace_max_abs_probability_residual or 0.0,
        ),
        "binary_q0_recovery_error": binary_recovery_error,
        "max_relation_accounting_error": accounting_error,
        "exact_7event_signflip_p": sign_test["one_sided_p_value"],
        "holm_adjusted_p": holm["adjusted_p_values"]["informative"],
        "group_bootstrap_clusters": boot["groups"],
        "direct_full_joint_nll": cell_metrics["raw_native_methods"]["direct_joint_natural_erm"]["populations"]["full"]["joint_nll"],
        "artifact_validation": artifact_check,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
