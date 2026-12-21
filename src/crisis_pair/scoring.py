"""Portable scoring and aggregation for the native-pair experiment.

Labels are supplied after joining each label-blind prediction artifact to its
prepared manifest by ``sample_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .projection import (
    MARGINAL_AND_TRACE_CONTROL,
    MARGINAL_CONTROL,
    ProjectionControls,
    probabilities_to_log_probs,
    project_controls,
)


TASK_ORDER = ("informative", "humanitarian5")
EVENT_ORDER = (
    "california_wildfires",
    "hurricane_harvey",
    "hurricane_irma",
    "hurricane_maria",
    "iraq_iran_earthquake",
    "mexico_earthquake",
    "srilanka_floods",
)
SEED_ORDER = (13, 37, 71)
TASK_CLASS_COUNT = {"informative": 2, "humanitarian5": 5}

ARTIFACT_TO_METHOD = {
    "q0": "q0",
    "cross": "cross_conditioned_natural_erm",
    "direct": "direct_joint_natural_erm",
    "rank8": "anchored_rank8_natural_erm",
    "groupdro": "direct_joint_event_relation_groupdro",
}
AGREEMENT_ARTIFACT_KEY = "agreement_head"
AGREEMENT_METHOD = "agreed_fusion_natural_erm"
FULL_PAIR_METHODS = (
    "q0",
    "cross_conditioned_natural_erm",
    "direct_joint_natural_erm",
    "anchored_rank8_natural_erm",
    "direct_joint_event_relation_groupdro",
)
NON_Q0_METHODS = FULL_PAIR_METHODS[1:]
DIRECT_METHOD = "direct_joint_natural_erm"

NLL_DECOMPOSITION_TOLERANCE = 1e-10
NORMALIZATION_TOLERANCE = 1e-10
RANK_TIE_TOLERANCE = 0.005
RELIABILITY_BIN_COUNT = 10
PRIMARY_ALPHA = 0.05

SCORE_FILE_SCHEMAS = {
    "cell_metrics.json": "BENCHMARK_OUTER_CELL_METRICS_V1",
    "event_and_task_summaries.json": "BENCHMARK_OUTER_EVENT_AND_TASK_SUMMARIES_V1",
    "population_tables.json": "BENCHMARK_OUTER_POPULATION_TABLES_V1",
    "reliability_bins.json": "BENCHMARK_OUTER_RELIABILITY_BINS_V1",
    "rankings_and_reversals.json": "BENCHMARK_OUTER_RANKINGS_AND_REVERSALS_V1",
    "projection_reports.json": "BENCHMARK_OUTER_PROJECTION_REPORTS_V1",
    "primary_inference.json": "BENCHMARK_OUTER_PRIMARY_INFERENCE_V1",
}


class ScoringError(RuntimeError):
    """Raised when an artifact, label join, metric, or roster is invalid."""


def _logsumexp(value: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    maximum = np.max(value, axis=axis, keepdims=True)
    result = maximum + np.log(np.sum(np.exp(value - maximum), axis=axis, keepdims=True))
    return np.squeeze(result, axis=axis)


def class_probabilities_to_log_probs(
    probabilities: np.ndarray, *, tolerance: float = 2e-6
) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or np.any(values <= 0.0)
    ):
        raise ScoringError("class probabilities must be finite, positive, and shaped (N,K)")
    totals = values.sum(axis=1)
    if np.max(np.abs(totals - 1.0)) > tolerance:
        raise ScoringError("class probability rows are not normalized")
    logs = np.log(values)
    return np.asarray(logs - _logsumexp(logs, axis=1)[:, None], dtype=np.float64)


def fixed_axis_macro_f1(
    truth: Sequence[int] | np.ndarray,
    prediction: Sequence[int] | np.ndarray,
    *,
    class_count: int,
) -> float:
    """Macro-F1 over the fixed support; absent class contributions are zero."""

    observed = np.asarray(truth, dtype=np.int64)
    predicted = np.asarray(prediction, dtype=np.int64)
    if (
        observed.ndim != 1
        or predicted.shape != observed.shape
        or observed.size == 0
        or class_count < 2
        or np.any(observed < 0)
        or np.any(observed >= class_count)
        or np.any(predicted < 0)
        or np.any(predicted >= class_count)
    ):
        raise ScoringError("invalid fixed-axis macro-F1 input")
    scores: list[float] = []
    for label in range(class_count):
        tp = int(np.count_nonzero((observed == label) & (predicted == label)))
        fp = int(np.count_nonzero((observed != label) & (predicted == label)))
        fn = int(np.count_nonzero((observed == label) & (predicted != label)))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2.0 * tp / denominator)
    return float(np.mean(np.asarray(scores, dtype=np.float64)))


def reliability_summary(
    agreement_probability: Sequence[float] | np.ndarray,
    agreement_truth: Sequence[bool] | np.ndarray,
) -> dict[str, Any]:
    probability = np.asarray(agreement_probability, dtype=np.float64)
    truth = np.asarray(agreement_truth, dtype=np.bool_)
    if (
        probability.ndim != 1
        or truth.shape != probability.shape
        or probability.size == 0
        or not np.isfinite(probability).all()
        or np.any(probability < 0.0)
        or np.any(probability > 1.0 + 1e-12)
    ):
        raise ScoringError("invalid reliability inputs")
    indices = np.minimum(
        np.floor(RELIABILITY_BIN_COUNT * probability).astype(np.int64),
        RELIABILITY_BIN_COUNT - 1,
    )
    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for index in range(RELIABILITY_BIN_COUNT):
        selected = indices == index
        count = int(np.count_nonzero(selected))
        row: dict[str, Any] = {
            "bin_index": index,
            "lower": index / RELIABILITY_BIN_COUNT,
            "upper": (index + 1) / RELIABILITY_BIN_COUNT,
            "count": count,
        }
        if count == 0:
            row.update(
                mean_confidence=None,
                empirical_agreement_frequency=None,
                absolute_gap=None,
            )
        else:
            confidence = float(np.mean(probability[selected]))
            frequency = float(np.mean(truth[selected].astype(np.float64)))
            gap = abs(confidence - frequency)
            ece += count * gap / probability.size
            mce = max(mce, gap)
            row.update(
                mean_confidence=confidence,
                empirical_agreement_frequency=frequency,
                absolute_gap=gap,
            )
        bins.append(row)
    return {"bins": bins, "ece": float(ece), "mce": float(mce)}


def _population_metric(
    selected: np.ndarray,
    *,
    joint_nll: np.ndarray,
    text_nll: np.ndarray,
    image_nll: np.ndarray,
    relation_nll: np.ndarray,
    conditional_nll: np.ndarray,
    pair_truth: np.ndarray,
    pair_prediction: np.ndarray,
    text_truth: np.ndarray,
    text_prediction: np.ndarray,
    image_truth: np.ndarray,
    image_prediction: np.ndarray,
    agreement_truth: np.ndarray,
    agreement_probability: np.ndarray,
    class_count: int,
) -> dict[str, Any]:
    if not np.any(selected):
        raise ScoringError("a score population is empty")
    yt = text_truth[selected]
    yi = image_truth[selected]
    ya = agreement_truth[selected]
    pa = agreement_probability[selected]
    relation_prediction = pa >= 0.5
    reliability = reliability_summary(pa, ya)
    return {
        "row_count": int(np.count_nonzero(selected)),
        "joint_nll": float(np.mean(joint_nll[selected])),
        "text_nll": float(np.mean(text_nll[selected])),
        "image_nll": float(np.mean(image_nll[selected])),
        "relation_mass_nll": float(np.mean(relation_nll[selected])),
        "conditional_pair_nll": float(np.mean(conditional_nll[selected])),
        "pair_accuracy": float(np.mean(pair_prediction[selected] == pair_truth[selected])),
        "pair_macro_f1_fixed_k_squared": fixed_axis_macro_f1(
            pair_truth[selected], pair_prediction[selected], class_count=class_count**2
        ),
        "text_accuracy": float(np.mean(text_prediction[selected] == yt)),
        "text_macro_f1_fixed_k": fixed_axis_macro_f1(
            yt, text_prediction[selected], class_count=class_count
        ),
        "image_accuracy": float(np.mean(image_prediction[selected] == yi)),
        "image_macro_f1_fixed_k": fixed_axis_macro_f1(
            yi, image_prediction[selected], class_count=class_count
        ),
        "relation_accuracy": float(np.mean(relation_prediction == ya)),
        "relation_macro_f1_fixed_2": fixed_axis_macro_f1(
            ya.astype(np.int64), relation_prediction.astype(np.int64), class_count=2
        ),
        "agreement_brier": float(np.mean((pa - ya.astype(np.float64)) ** 2)),
        "agreement_ece": reliability["ece"],
        "agreement_mce": reliability["mce"],
        "reliability_bins": reliability["bins"],
    }


def score_native_joint_log_probabilities(
    joint_log_probabilities: np.ndarray,
    y_text: Sequence[int] | np.ndarray,
    y_image: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Score a normalized joint forecast with no clipping or loss floor."""

    logs = np.asarray(joint_log_probabilities, dtype=np.float64)
    text_truth = np.asarray(y_text, dtype=np.int64)
    image_truth = np.asarray(y_image, dtype=np.int64)
    if (
        logs.ndim != 3
        or logs.shape[0] == 0
        or logs.shape[1] != logs.shape[2]
        or text_truth.shape != (logs.shape[0],)
        or image_truth.shape != text_truth.shape
        or not np.isfinite(logs).all()
    ):
        raise ScoringError("invalid native-joint scoring tensor")
    n, k, _ = logs.shape
    if np.any(text_truth < 0) or np.any(text_truth >= k) or np.any(image_truth < 0) or np.any(image_truth >= k):
        raise ScoringError("native labels lie outside the forecast axis")
    if np.max(np.abs(_logsumexp(logs, axis=(1, 2)))) > NORMALIZATION_TOLERANCE:
        raise ScoringError("joint log probabilities are not normalized")

    rows = np.arange(n)
    text_log = _logsumexp(logs, axis=2)
    image_log = _logsumexp(logs, axis=1)
    diagonal_log = logs[:, np.arange(k), np.arange(k)]
    log_agreement = _logsumexp(diagonal_log, axis=1)
    off_diagonal = ~np.eye(k, dtype=np.bool_)
    log_disagreement = _logsumexp(logs[:, off_diagonal], axis=1)
    agreement = text_truth == image_truth
    if not agreement.any() or agreement.all():
        raise ScoringError("each event must contain agreement and disagreement rows")

    selected_log = logs[rows, text_truth, image_truth]
    selected_relation_log = np.where(agreement, log_agreement, log_disagreement)
    joint_nll = -selected_log
    relation_nll = -selected_relation_log
    conditional_nll = -(selected_log - selected_relation_log)
    decomposition_error = np.abs(joint_nll - relation_nll - conditional_nll)
    if np.max(decomposition_error) > NLL_DECOMPOSITION_TOLERANCE:
        raise ScoringError("rowwise NLL accounting identity failed")

    text_nll = -text_log[rows, text_truth]
    image_nll = -image_log[rows, image_truth]
    pair_truth = text_truth * k + image_truth
    pair_prediction = np.argmax(logs.reshape(n, k * k), axis=1)
    text_prediction = np.argmax(text_log, axis=1)
    image_prediction = np.argmax(image_log, axis=1)
    agreement_probability = np.exp(log_agreement)
    masks = {
        "full": np.ones(n, dtype=np.bool_),
        "natural_agreement": agreement,
        "natural_disagreement": ~agreement,
    }
    populations = {
        name: _population_metric(
            selected,
            joint_nll=joint_nll,
            text_nll=text_nll,
            image_nll=image_nll,
            relation_nll=relation_nll,
            conditional_nll=conditional_nll,
            pair_truth=pair_truth,
            pair_prediction=pair_prediction,
            text_truth=text_truth,
            text_prediction=text_prediction,
            image_truth=image_truth,
            image_prediction=image_prediction,
            agreement_truth=agreement,
            agreement_probability=agreement_probability,
            class_count=k,
        )
        for name, selected in masks.items()
    }
    conditional_diagonal = diagonal_log - log_agreement[:, None]
    agreement_rows = np.flatnonzero(agreement)
    agreement_targets = text_truth[agreement]
    predictions = np.argmax(conditional_diagonal[agreement_rows], axis=1)
    conditional_loss = -conditional_diagonal[agreement_rows, agreement_targets]
    return {
        "populations": populations,
        "agreement_conditional_kway": {
            "row_count": int(agreement_rows.size),
            "conditional_kway_nll": float(np.mean(conditional_loss)),
            "accuracy": float(np.mean(predictions == agreement_targets)),
            "macro_f1_fixed_k": fixed_axis_macro_f1(
                agreement_targets, predictions, class_count=k
            ),
        },
        "max_abs_row_decomposition_error": float(np.max(decomposition_error)),
    }


def score_native_joint_probabilities(
    probabilities: np.ndarray,
    y_text: Sequence[int] | np.ndarray,
    y_image: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    logs = probabilities_to_log_probs(probabilities)
    return score_native_joint_log_probabilities(logs, y_text, y_image)


def score_agreement_head_log_probabilities(
    class_log_probabilities: np.ndarray,
    y_text: Sequence[int] | np.ndarray,
    y_image: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    logs = np.asarray(class_log_probabilities, dtype=np.float64)
    text = np.asarray(y_text, dtype=np.int64)
    image = np.asarray(y_image, dtype=np.int64)
    if (
        logs.ndim != 2
        or logs.shape[0] == 0
        or text.shape != (logs.shape[0],)
        or image.shape != text.shape
        or not np.isfinite(logs).all()
        or np.max(np.abs(_logsumexp(logs, axis=1))) > NORMALIZATION_TOLERANCE
    ):
        raise ScoringError("invalid agreement-head log probabilities")
    agreement = text == image
    if not agreement.any() or agreement.all():
        raise ScoringError("agreement-head event needs both relations")
    selected = logs[agreement]
    targets = text[agreement]
    if np.any(targets < 0) or np.any(targets >= logs.shape[1]):
        raise ScoringError("agreement-head target lies outside the class axis")
    rows = np.arange(targets.size)
    predictions = np.argmax(selected, axis=1)
    return {
        "row_count": int(targets.size),
        "conditional_kway_nll": float(np.mean(-selected[rows, targets])),
        "accuracy": float(np.mean(predictions == targets)),
        "macro_f1_fixed_k": fixed_axis_macro_f1(
            targets, predictions, class_count=logs.shape[1]
        ),
    }


def score_agreement_head_probabilities(
    probabilities: np.ndarray,
    y_text: Sequence[int] | np.ndarray,
    y_image: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    return score_agreement_head_log_probabilities(
        class_probabilities_to_log_probs(probabilities), y_text, y_image
    )


def _proper_coordinates(metrics: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    names = (
        "joint_nll",
        "text_nll",
        "image_nll",
        "relation_mass_nll",
        "conditional_pair_nll",
    )
    return {
        population: {name: float(record[name]) for name in names}
        for population, record in metrics["populations"].items()
    }


def _coordinate_delta(later: Mapping[str, Any], earlier: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    a = _proper_coordinates(later)
    b = _proper_coordinates(earlier)
    return {
        population: {name: a[population][name] - b[population][name] for name in a[population]}
        for population in a
    }


def _prevalence(values: np.ndarray, class_count: int) -> dict[str, Any]:
    counts = np.bincount(values, minlength=class_count).astype(np.int64)
    return {"counts": counts.tolist(), "rates": (counts / values.size).tolist()}


def population_table(y_text: np.ndarray, y_image: np.ndarray, *, class_count: int) -> dict[str, Any]:
    text = np.asarray(y_text, dtype=np.int64)
    image = np.asarray(y_image, dtype=np.int64)
    agreement = text == image
    pair = text * class_count + image
    result: dict[str, Any] = {
        "agreement_rate": float(np.mean(agreement)),
        "disagreement_rate": float(np.mean(~agreement)),
        "prevalence": {},
    }
    for name, selected in (
        ("full", np.ones(text.size, dtype=np.bool_)),
        ("natural_agreement", agreement),
        ("natural_disagreement", ~agreement),
    ):
        result["prevalence"][name] = {
            "text": _prevalence(text[selected], class_count),
            "image": _prevalence(image[selected], class_count),
            "ordered_pair": _prevalence(pair[selected], class_count**2),
        }
    return result


def score_cell(
    *,
    task: str,
    outer_event: str,
    seed: int,
    probabilities: Mapping[str, np.ndarray],
    y_text: np.ndarray,
    y_image: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Score one portable prediction artifact and compute its controls."""

    if task not in TASK_CLASS_COUNT or outer_event not in EVENT_ORDER or seed not in SEED_ORDER:
        raise ScoringError("cell task/event/seed is outside the reported roster")
    expected = {*ARTIFACT_TO_METHOD, AGREEMENT_ARTIFACT_KEY}
    if not expected.issubset(probabilities):
        raise ScoringError(f"prediction artifact is missing keys: {sorted(expected - set(probabilities))}")
    k = TASK_CLASS_COUNT[task]
    n = len(y_text)
    logs: dict[str, np.ndarray] = {}
    for artifact_key, method in ARTIFACT_TO_METHOD.items():
        array = np.asarray(probabilities[artifact_key])
        if array.shape != (n, k, k):
            raise ScoringError(f"{artifact_key} must have shape {(n, k, k)}")
        logs[method] = probabilities_to_log_probs(array, name=artifact_key)
    agreement_probability = np.asarray(probabilities[AGREEMENT_ARTIFACT_KEY])
    if agreement_probability.shape != (n, k):
        raise ScoringError(f"agreement_head must have shape {(n, k)}")
    agreement_logs = class_probabilities_to_log_probs(agreement_probability)

    raw = {
        method: score_native_joint_log_probabilities(logs[method], y_text, y_image)
        for method in FULL_PAIR_METHODS
    }
    projected_logs: dict[str, ProjectionControls] = {
        method: project_controls(logs[method], logs["q0"])
        for method in NON_Q0_METHODS
    }
    controls = {
        method: {
            MARGINAL_CONTROL: score_native_joint_log_probabilities(
                results.marginal_only.joint_log_probs, y_text, y_image
            ),
            MARGINAL_AND_TRACE_CONTROL: score_native_joint_log_probabilities(
                results.marginal_and_trace.joint_log_probs, y_text, y_image
            ),
        }
        for method, results in projected_logs.items()
    }
    compatibility = {
        method: raw[method]["agreement_conditional_kway"] for method in FULL_PAIR_METHODS
    }
    compatibility[AGREEMENT_METHOD] = score_agreement_head_log_probabilities(
        agreement_logs, y_text, y_image
    )
    projection_methods: dict[str, Any] = {}
    for method in NON_Q0_METHODS:
        marginal = controls[method][MARGINAL_CONTROL]
        trace = controls[method][MARGINAL_AND_TRACE_CONTROL]
        projection_methods[method] = {
            "raw_to_q0_marginal_control_loss_change": _coordinate_delta(marginal, raw[method]),
            "q0_marginal_to_q0_marginal_and_trace_control_loss_change": _coordinate_delta(trace, marginal),
        }

    agreement = np.asarray(y_text) == np.asarray(y_image)
    metrics = {
        "task": task,
        "outer_event": outer_event,
        "seed": int(seed),
        "raw_native_methods": raw,
        "descriptive_projection_controls": controls,
        "agreement_compatibility": compatibility,
    }
    population = {
        "task": task,
        "outer_event": outer_event,
        "full_row_count": int(n),
        "natural_agreement_row_count": int(np.count_nonzero(agreement)),
        "natural_disagreement_row_count": int(np.count_nonzero(~agreement)),
        **population_table(np.asarray(y_text), np.asarray(y_image), class_count=k),
    }
    projection_report = {
        "task": task,
        "outer_event": outer_event,
        "seed": int(seed),
        "methods": projection_methods,
    }
    return metrics, population, projection_report


@dataclass(frozen=True)
class PrimaryLossCell:
    task: str
    outer_event: str
    seed: int
    q0_agreement_joint_nll: float
    direct_agreement_joint_nll: float
    q0_disagreement_joint_nll: float
    direct_disagreement_joint_nll: float


def one_sided_exact_sign_flip(values: Sequence[float]) -> dict[str, Any]:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise ScoringError("the reported exact test requires seven finite event effects")
    observed = float(np.mean(vector))
    statistics = np.asarray(
        [np.mean(vector * np.asarray(signs)) for signs in itertools.product((-1.0, 1.0), repeat=7)]
    )
    count = int(np.count_nonzero(statistics >= observed))
    return {
        "observed_mean": observed,
        "enumerated_sign_vectors": 128,
        "greater_or_equal_count": count,
        "one_sided_p_value": count / 128.0,
    }


def holm_step_down(
    raw_p_values: Mapping[str, float],
    *,
    locked_order: Sequence[str] = TASK_ORDER,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    tasks = tuple(locked_order)
    if set(raw_p_values) != set(tasks):
        raise ScoringError("Holm family differs from the two task family")
    order_index = {task: index for index, task in enumerate(tasks)}
    ordered = sorted(tasks, key=lambda task: (float(raw_p_values[task]), order_index[task]))
    adjusted: dict[str, float] = {}
    rejected = {task: False for task in tasks}
    running = 0.0
    still_rejecting = True
    rows = []
    for rank, task in enumerate(ordered, start=1):
        raw = float(raw_p_values[task])
        multiplier = len(tasks) - rank + 1
        running = max(running, min(1.0, multiplier * raw))
        threshold = alpha / multiplier
        if still_rejecting and raw <= threshold:
            rejected[task] = True
        else:
            still_rejecting = False
        adjusted[task] = running
        rows.append(
            {
                "rank": rank,
                "task": task,
                "raw_p_value": raw,
                "threshold": threshold,
                "adjusted_p_value": running,
                "rejected": rejected[task],
            }
        )
    return {
        "alpha": alpha,
        "tie_order": list(tasks),
        "ordered_calculations": rows,
        "adjusted_p_values": adjusted,
        "rejected": rejected,
    }


def _effect_description(values: Sequence[float]) -> dict[str, Any]:
    vector = tuple(float(value) for value in values)
    wins = sum(value >= RANK_TIE_TOLERANCE for value in vector)
    losses = sum(value <= -RANK_TIE_TOLERANCE for value in vector)
    return {
        "effects_in_locked_event_order": list(vector),
        "equal_event_mean": float(np.mean(vector)),
        "median": float(np.median(vector)),
        "range": [float(min(vector)), float(max(vector))],
        "wins": int(wins),
        "ties": int(7 - wins - losses),
        "losses": int(losses),
        "win_tie_loss_tolerance_nats": RANK_TIE_TOLERANCE,
    }


def build_primary_inference(cells: Sequence[PrimaryLossCell]) -> dict[str, Any]:
    lookup = {(c.task, c.outer_event, c.seed): c for c in cells}
    expected = {(task, event, seed) for task in TASK_ORDER for event in EVENT_ORDER for seed in SEED_ORDER}
    if set(lookup) != expected or len(lookup) != len(cells):
        raise ScoringError("primary cells do not match the complete task/event/seed roster")
    tasks: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for task in TASK_ORDER:
        agreement_effects = []
        disagreement_effects = []
        for event in EVENT_ORDER:
            records = [lookup[(task, event, seed)] for seed in SEED_ORDER]
            agreement_effects.append(
                float(np.mean([x.q0_agreement_joint_nll - x.direct_agreement_joint_nll for x in records]))
            )
            disagreement_effects.append(
                float(np.mean([x.direct_disagreement_joint_nll - x.q0_disagreement_joint_nll for x in records]))
            )
        a_test = one_sided_exact_sign_flip(agreement_effects)
        d_test = one_sided_exact_sign_flip(disagreement_effects)
        p_value = max(a_test["one_sided_p_value"], d_test["one_sided_p_value"])
        raw_p[task] = p_value
        tasks[task] = {
            "event_order": list(EVENT_ORDER),
            "agreement_benefit": {**_effect_description(agreement_effects), "exact_test": a_test},
            "disagreement_harm": {**_effect_description(disagreement_effects), "exact_test": d_test},
            "intersection_union_raw_p_value": p_value,
        }
    holm = holm_step_down(raw_p)
    for task in TASK_ORDER:
        tasks[task]["holm_adjusted_p_value"] = holm["adjusted_p_values"][task]
        tasks[task]["primary_null_rejected"] = holm["rejected"][task]
        tasks[task]["registered_claim_passes"] = holm["rejected"][task]
    return {
        "event_is_only_inferential_unit": True,
        "seed_effects_averaged_within_event_first": True,
        "tasks": tasks,
        "holm_two_task_family": holm,
        "all_other_comparisons_are_secondary_or_descriptive": True,
    }


def _numeric_tree_summary(values: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not values:
        raise ScoringError("cannot summarize an empty registry")

    def recurse(items: Sequence[Any]) -> Any:
        first = items[0]
        if isinstance(first, Mapping):
            if any(not isinstance(item, Mapping) or set(item) != set(first) for item in items):
                raise ScoringError("metric registries differ across units")
            return {key: recurse([item[key] for item in items]) for key in first}
        if isinstance(first, bool) or first is None or isinstance(first, str):
            return first if all(item == first for item in items) else None
        if isinstance(first, (int, float)):
            numeric = np.asarray(items, dtype=np.float64)
            return {
                "mean": float(np.mean(numeric)),
                "sample_standard_deviation_ddof_1": (
                    float(np.std(numeric, ddof=1)) if len(numeric) > 1 else None
                ),
            }
        if isinstance(first, list):
            return None
        raise ScoringError("unsupported summary leaf")

    return recurse(values)


def _mean_numeric_tree(value: Any) -> Any:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, Mapping)):
        if not value:
            raise ScoringError("cannot average an empty registry")
        first = value[0]
        if isinstance(first, Mapping):
            return {key: _mean_numeric_tree([item[key] for item in value]) for key in first}
        if isinstance(first, list):
            return None
        if isinstance(first, bool) or first is None or isinstance(first, str):
            return first if all(item == first for item in value) else None
        return float(np.mean(np.asarray(value, dtype=np.float64)))
    if isinstance(value, Mapping):
        return {key: _mean_numeric_tree(item) for key, item in value.items()}
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    raise ScoringError("unsupported mean leaf")


def _raw_nll(record: Mapping[str, Any], method: str, population: str) -> float:
    return float(record["raw_native_methods"][method]["populations"][population]["joint_nll"])


def _rank_record(task: str, event: str | None, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    means = {
        population: {
            method: float(np.mean([_raw_nll(item, method, population) for item in records]))
            for method in FULL_PAIR_METHODS
        }
        for population in ("full", "natural_agreement")
    }
    pairwise = []
    reversals = []
    for left, right in itertools.combinations(FULL_PAIR_METHODS, 2):
        full = means["full"][left] - means["full"][right]
        agreement = means["natural_agreement"][left] - means["natural_agreement"][right]
        reversal = abs(full) >= RANK_TIE_TOLERANCE and abs(agreement) >= RANK_TIE_TOLERANCE and np.sign(full) != np.sign(agreement)

        def order(difference: float) -> str:
            if abs(difference) < RANK_TIE_TOLERANCE:
                return "tie"
            return "left_better" if difference < 0 else "right_better"

        row = {
            "left": left,
            "right": right,
            "full_left_minus_right_nll": full,
            "agreement_left_minus_right_nll": agreement,
            "full_order": order(full),
            "agreement_order": order(agreement),
            "conditioning_induced_rank_reversal": bool(reversal),
        }
        pairwise.append(row)
        if reversal:
            reversals.append({"left": left, "right": right})
    return {
        "task": task,
        "outer_event": event,
        "seed_averaged_joint_nll": means,
        "pairwise_orders": pairwise,
        "rank_reversals": reversals,
        "rank_tie_tolerance_nats_strictly_less_than": RANK_TIE_TOLERANCE,
    }


def build_score_registry(
    cell_metrics: Sequence[Mapping[str, Any]],
    population_records: Sequence[Mapping[str, Any]],
    projection_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate the complete 42-cell roster exactly as reported."""

    lookup = {(x["task"], x["outer_event"], int(x["seed"])): x for x in cell_metrics}
    expected = {(task, event, seed) for task in TASK_ORDER for event in EVENT_ORDER for seed in SEED_ORDER}
    if set(lookup) != expected or len(lookup) != len(cell_metrics):
        raise ScoringError("cell metrics do not match the complete 42-cell roster")
    populations = {(x["task"], x["outer_event"]): x for x in population_records}
    if set(populations) != {(task, event) for task in TASK_ORDER for event in EVENT_ORDER}:
        raise ScoringError("population records do not match the 14 task-event cells")

    event_summaries = []
    task_summaries = []
    event_rankings = []
    task_rankings = []
    for task in TASK_ORDER:
        event_mean_records = []
        for event in EVENT_ORDER:
            records = [lookup[(task, event, seed)] for seed in SEED_ORDER]
            metric_only = [
                {
                    "raw_native_methods": x["raw_native_methods"],
                    "descriptive_projection_controls": x["descriptive_projection_controls"],
                    "agreement_compatibility": x["agreement_compatibility"],
                }
                for x in records
            ]
            event_summaries.append(
                {
                    "task": task,
                    "outer_event": event,
                    "seed_order": list(SEED_ORDER),
                    "metrics": _numeric_tree_summary(metric_only),
                }
            )
            event_mean_records.append(_mean_numeric_tree(metric_only))
            event_rankings.append(_rank_record(task, event, records))
        task_summaries.append(
            {
                "task": task,
                "event_order": list(EVENT_ORDER),
                "equal_event_metrics": _numeric_tree_summary(event_mean_records),
            }
        )
        task_rankings.append(
            _rank_record(
                task,
                None,
                [
                    {
                        "raw_native_methods": {
                            method: {
                                "populations": {
                                    population: {
                                        "joint_nll": float(
                                            np.mean(
                                                [
                                                    _raw_nll(lookup[(task, event, seed)], method, population)
                                                    for seed in SEED_ORDER
                                                ]
                                            )
                                        )
                                    }
                                    for population in ("full", "natural_agreement")
                                }
                            }
                            for method in FULL_PAIR_METHODS
                        }
                    }
                    for event in EVENT_ORDER
                ],
            )
        )

    primary_cells = []
    for task in TASK_ORDER:
        for event in EVENT_ORDER:
            for seed in SEED_ORDER:
                record = lookup[(task, event, seed)]
                primary_cells.append(
                    PrimaryLossCell(
                        task=task,
                        outer_event=event,
                        seed=seed,
                        q0_agreement_joint_nll=_raw_nll(record, "q0", "natural_agreement"),
                        direct_agreement_joint_nll=_raw_nll(record, DIRECT_METHOD, "natural_agreement"),
                        q0_disagreement_joint_nll=_raw_nll(record, "q0", "natural_disagreement"),
                        direct_disagreement_joint_nll=_raw_nll(record, DIRECT_METHOD, "natural_disagreement"),
                    )
                )
    reliability = [
        {
            "task": record["task"],
            "outer_event": record["outer_event"],
            "seed": record["seed"],
            "raw_native_methods": {
                method: {
                    population: record["raw_native_methods"][method]["populations"][population]["reliability_bins"]
                    for population in ("full", "natural_agreement", "natural_disagreement")
                }
                for method in FULL_PAIR_METHODS
            },
        }
        for record in cell_metrics
    ]
    return {
        "cell_metrics": list(cell_metrics),
        "event_and_task_summaries": {
            "event_seed_averaged": event_summaries,
            "task_equal_event": task_summaries,
        },
        "population_tables": [populations[(task, event)] for task in TASK_ORDER for event in EVENT_ORDER],
        "reliability_bins": reliability,
        "rankings_and_reversals": {
            "event_seed_averaged": event_rankings,
            "task_equal_event": task_rankings,
        },
        "projection_reports": list(projection_reports),
        "primary_inference": build_primary_inference(primary_cells),
    }


def write_score_bundle(registry: Mapping[str, Any], output_dir: Path | str) -> list[Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload_by_file = {
        "cell_metrics.json": registry["cell_metrics"],
        "event_and_task_summaries.json": registry["event_and_task_summaries"],
        "population_tables.json": registry["population_tables"],
        "reliability_bins.json": registry["reliability_bins"],
        "rankings_and_reversals.json": registry["rankings_and_reversals"],
        "projection_reports.json": registry["projection_reports"],
        "primary_inference.json": registry["primary_inference"],
    }
    paths = []
    for name, data in payload_by_file.items():
        path = output / name
        path.write_text(
            json.dumps(
                {"data": data, "data_schema": SCORE_FILE_SCHEMAS[name]},
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


__all__ = [
    "AGREEMENT_ARTIFACT_KEY",
    "AGREEMENT_METHOD",
    "ARTIFACT_TO_METHOD",
    "DIRECT_METHOD",
    "EVENT_ORDER",
    "FULL_PAIR_METHODS",
    "NON_Q0_METHODS",
    "PrimaryLossCell",
    "RANK_TIE_TOLERANCE",
    "SCORE_FILE_SCHEMAS",
    "SEED_ORDER",
    "ScoringError",
    "TASK_CLASS_COUNT",
    "TASK_ORDER",
    "build_primary_inference",
    "build_score_registry",
    "class_probabilities_to_log_probs",
    "fixed_axis_macro_f1",
    "holm_step_down",
    "one_sided_exact_sign_flip",
    "population_table",
    "reliability_summary",
    "score_agreement_head_log_probabilities",
    "score_agreement_head_probabilities",
    "score_cell",
    "score_native_joint_log_probabilities",
    "score_native_joint_probabilities",
    "write_score_bundle",
]
