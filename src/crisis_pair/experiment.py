"""Portable orchestration for source selection and six-source outer refits."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import Tensor, nn

from .features import load_frozen_feature_table
from .models import (
    AGREEMENT,
    CROSS,
    DIRECT,
    GROUPDRO,
    METHODS,
    OUTPUT_NAMES,
    Q0,
    RANK8,
    UnaryProduct,
    build_model,
)
from .training import (
    FitSettings,
    TensorSplit,
    agreement_validation_score,
    fit_checkpoints,
    joint_validation_scores,
    resolve_device,
    set_deterministic_seed,
    source_event_balanced_feature_means,
)


@dataclass(frozen=True)
class TaskData:
    task: str
    event_names: tuple[str, ...]
    sample_ids: np.ndarray
    row_events: np.ndarray
    split: TensorSplit
    num_classes: int

    @property
    def dimension(self) -> int:
        return int(self.split.text.shape[1])

    def rows_for_events(self, names: Sequence[str]) -> Tensor:
        indices = [self.event_names.index(name) for name in names]
        mask = torch.zeros_like(self.split.event_index, dtype=torch.bool)
        for index in indices:
            mask |= self.split.event_index.eq(index)
        if not mask.any():
            raise ValueError("event subset is empty")
        return mask

    def split_for_events(self, names: Sequence[str]) -> TensorSplit:
        return self.split.subset(self.rows_for_events(names))

    def sample_ids_for_event(self, name: str) -> np.ndarray:
        result = self.sample_ids[self.row_events == name]
        if not len(result):
            raise ValueError(f"event {name} is empty")
        return result


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    config = read_json(path)
    required = {
        "schema_version",
        "feature_extractor",
        "events",
        "tasks",
        "models",
        "optimizer",
        "selection",
        "outer",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"experiment config is missing: {sorted(missing)}")
    events = config["events"]
    if not isinstance(events, list) or len(events) != 7 or len(set(events)) != 7:
        raise ValueError("experiment config must define seven unique events")
    if tuple(config["outer"]["seeds"]) != (13, 37, 71):
        raise ValueError("reported outer seeds must be [13, 37, 71]")
    return config


def load_selected_epochs(path: str | Path) -> dict[str, Any]:
    raw = read_json(path)
    if "selected_epochs" in raw and isinstance(raw["selected_epochs"], dict):
        tasks_raw = raw["selected_epochs"]
    else:
        tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, dict):
        raise ValueError("selected-epoch file lacks a tasks or selected_epochs mapping")
    normalized_tasks: dict[str, dict[str, dict[str, int]]] = {}
    for task, event_map in tasks_raw.items():
        if not isinstance(event_map, dict):
            raise TypeError(f"selected epochs for {task} must be an object")
        normalized_tasks[task] = {}
        for event, method_map in event_map.items():
            if not isinstance(method_map, dict) or set(method_map) != set(METHODS):
                raise ValueError(f"{task}/{event} does not cover the six methods")
            clean_methods: dict[str, int] = {}
            for method, value in method_map.items():
                epoch = (
                    value.get("selected_epoch")
                    if isinstance(value, Mapping)
                    else value
                )
                if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                    raise ValueError(f"{task}/{event} contains an invalid selected epoch")
                clean_methods[method] = epoch
            normalized_tasks[task][event] = clean_methods
    return {"schema_version": 1, "tasks": normalized_tasks}


def _manifest_path(
    config: Mapping[str, Any], task: str, manifest_dir: str | Path
) -> Path:
    filename = str(config["tasks"][task]["manifest"])
    return Path(manifest_dir) / filename


def load_task_data(
    config: Mapping[str, Any],
    task: str,
    *,
    manifest_dir: str | Path,
    feature_dir: str | Path,
    device: str | torch.device,
) -> TaskData:
    """Load and align one prepared task manifest to the shared feature cache."""

    if task not in config["tasks"]:
        raise ValueError(f"unknown task: {task}")
    task_spec = config["tasks"][task]
    dimension = int(config["feature_extractor"]["dimension"])
    table = load_frozen_feature_table(
        _manifest_path(config, task, manifest_dir),
        feature_dir,
        expected_dimension=dimension,
    )
    frame = table.manifest.reset_index(drop=True)
    required = {
        "sample_id",
        "event_name",
        "image_id",
        "label_text_id",
        "label_image_id",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"prepared manifest is missing: {sorted(missing)}")
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError("sample_id must be complete and unique")
    if int(config["feature_extractor"]["expected_rows"]) != len(frame):
        raise ValueError("prepared manifest has an unexpected retained-row count")

    events = tuple(str(value) for value in config["events"])
    observed = set(frame["event_name"].astype(str))
    if observed != set(events):
        raise ValueError("prepared manifest event set differs from the experiment config")
    event_to_index = {event: index for index, event in enumerate(events)}
    event_index = (
        frame["event_name"].astype(str).map(event_to_index).to_numpy(dtype=np.int64)
    )
    y_text = frame["label_text_id"].to_numpy(dtype=np.int64)
    y_image = frame["label_image_id"].to_numpy(dtype=np.int64)
    k = int(task_spec["num_classes"])
    if (
        y_text.min(initial=0) < 0
        or y_image.min(initial=0) < 0
        or y_text.max(initial=-1) >= k
        or y_image.max(initial=-1) >= k
    ):
        raise ValueError("prepared labels lie outside the configured class range")
    if int(table.label_count) != k:
        raise ValueError("feature-table label count differs from the task config")

    positions = table.positions(frame)
    text = np.asarray(table.text[positions], dtype=np.float32).copy()
    image = np.asarray(table.image[positions], dtype=np.float32).copy()
    torch_device = torch.device(device)
    split = TensorSplit(
        text=torch.from_numpy(text).to(torch_device),
        image=torch.from_numpy(image).to(torch_device),
        y_text=torch.from_numpy(y_text).to(torch_device),
        y_image=torch.from_numpy(y_image).to(torch_device),
        event_index=torch.from_numpy(event_index).to(torch_device),
    )
    return TaskData(
        task=task,
        event_names=events,
        sample_ids=frame["sample_id"].astype(str).to_numpy(),
        row_events=frame["event_name"].astype(str).to_numpy(),
        split=split,
        num_classes=k,
    )


def fit_settings(config: Mapping[str, Any]) -> FitSettings:
    optimizer = config["optimizer"]
    groupdro = config["models"]["groupdro"]
    return FitSettings(
        learning_rate=float(optimizer["learning_rate"]),
        weight_decay=float(optimizer["weight_decay"]),
        betas=tuple(float(value) for value in optimizer["betas"]),
        epsilon=float(optimizer["epsilon"]),
        gradient_clip=float(optimizer["gradient_clip_l2"]),
        group_dro_step_size=float(groupdro["adversary_step_size"]),
        group_dro_adjustment=float(groupdro["adjustment"]),
    )


def _new_model(
    config: Mapping[str, Any],
    data: TaskData,
    method: str,
    seed: int,
    *,
    anchor: UnaryProduct | None = None,
    source: TensorSplit | None = None,
    expected_events: Sequence[int] | None = None,
) -> nn.Module:
    set_deterministic_seed(seed)
    text_mean = image_mean = None
    if method == RANK8:
        if anchor is None or source is None or expected_events is None:
            raise ValueError("rank-8 construction needs a fitted source-only q0")
        text_mean, image_mean = source_event_balanced_feature_means(
            source, expected_events
        )
    model = build_model(
        method,
        data.dimension,
        data.dimension,
        data.num_classes,
        hidden_dim=int(config["models"]["hidden_dim"]),
        dropout=float(config["models"]["dropout"]),
        rank=int(config["models"]["rank8"]),
        anchor=anchor,
        text_mean=text_mean,
        image_mean=image_mean,
    )
    return model.to(data.split.text.device, dtype=torch.float32)


def _candidate_epochs(config: Mapping[str, Any], method: str) -> tuple[int, ...]:
    key = "q0_candidates" if method == Q0 else "head_candidates"
    epochs = tuple(int(value) for value in config["selection"][key])
    if not epochs or tuple(sorted(set(epochs))) != epochs or min(epochs) <= 0:
        raise ValueError(f"invalid candidate schedule for {method}")
    return epochs


def _load_checkpoint(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    model.load_state_dict(state, strict=True)
    model.eval()


def _rotation_scores(
    config: Mapping[str, Any],
    data: TaskData,
    *,
    outer_event: str,
    held_source_event: str,
    method: str,
    seed: int,
    epochs: Sequence[int],
    selected_q0_epoch: int | None = None,
) -> tuple[dict[int, float], dict[int, tuple[float, float]]]:
    source_events = [event for event in data.event_names if event != outer_event]
    fit_events = [event for event in source_events if event != held_source_event]
    train = data.split_for_events(fit_events)
    validation = data.split_for_events([held_source_event])
    expected = tuple(data.event_names.index(event) for event in fit_events)

    anchor: UnaryProduct | None = None
    if method == RANK8:
        if selected_q0_epoch is None or selected_q0_epoch <= 0:
            raise ValueError("rank-8 source OOF requires the selected q0 epoch")
        q0 = _new_model(config, data, Q0, seed)
        assert isinstance(q0, UnaryProduct)
        q0_fit = fit_checkpoints(
            q0,
            train,
            method=Q0,
            expected_events=expected,
            checkpoint_epochs=(selected_q0_epoch,),
            settings=fit_settings(config),
        )
        _load_checkpoint(q0, q0_fit.checkpoints[selected_q0_epoch])
        anchor = q0

    model = _new_model(
        config,
        data,
        method,
        seed,
        anchor=anchor,
        source=train,
        expected_events=expected,
    )
    result = fit_checkpoints(
        model,
        train,
        method=method,
        expected_events=expected,
        checkpoint_epochs=epochs,
        settings=fit_settings(config),
    )
    natural: dict[int, float] = {}
    relation: dict[int, tuple[float, float]] = {}
    for epoch in epochs:
        _load_checkpoint(model, result.checkpoints[int(epoch)])
        if method == AGREEMENT:
            natural[int(epoch)] = agreement_validation_score(model, validation)
        else:
            natural[int(epoch)], relation[int(epoch)] = joint_validation_scores(
                model, validation
            )
    return natural, relation


def _mean_by_epoch(
    rotations: Sequence[Mapping[int, float]], epochs: Sequence[int]
) -> dict[int, float]:
    return {
        int(epoch): float(np.mean([scores[int(epoch)] for scores in rotations]))
        for epoch in epochs
    }


def _select_natural(scores: Mapping[int, float], tie: float) -> int:
    best = min(scores.values())
    pool = [epoch for epoch, score in scores.items() if score - best < tie]
    return min(pool)


def _select_groupdro(
    natural: Mapping[int, float], worst_relation: Mapping[int, float], tie: float
) -> int:
    best_primary = min(worst_relation.values())
    primary = [
        epoch
        for epoch, score in worst_relation.items()
        if score - best_primary < tie
    ]
    best_secondary = min(natural[epoch] for epoch in primary)
    secondary = [
        epoch for epoch in primary if natural[epoch] - best_secondary < tie
    ]
    return min(secondary)


def _method_selection_record(
    method: str,
    selected_epoch: int,
    natural: Mapping[int, float],
    *,
    worst_relation: Mapping[int, float] | None = None,
    q0_score: float | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "selected_epoch": int(selected_epoch),
        "candidate_nll": {str(epoch): float(natural[epoch]) for epoch in natural},
    }
    if worst_relation is not None:
        record["candidate_worst_event_relation_nll"] = {
            str(epoch): float(worst_relation[epoch]) for epoch in worst_relation
        }
    if method == RANK8:
        assert q0_score is not None
        record["used_q0_fallback"] = selected_epoch == 0
        record["q0_oof_joint_nll"] = float(q0_score)
        record["gain_over_q0_nats"] = (
            0.0 if selected_epoch == 0 else float(q0_score - natural[selected_epoch])
        )
    return record


def select_source_cell(
    config: Mapping[str, Any], data: TaskData, outer_event: str
) -> dict[str, Any]:
    """Six-fold event OOF selection using only the six source events."""

    if outer_event not in data.event_names:
        raise ValueError(f"unknown outer event: {outer_event}")
    source_events = [event for event in data.event_names if event != outer_event]
    seed = int(config["selection"]["seed"])
    tie = float(config["selection"]["nll_tie"])
    gate = float(config["selection"]["rank8_gate"])

    q0_epochs = _candidate_epochs(config, Q0)
    q0_rotations = []
    for held in source_events:
        natural, _ = _rotation_scores(
            config,
            data,
            outer_event=outer_event,
            held_source_event=held,
            method=Q0,
            seed=seed,
            epochs=q0_epochs,
        )
        q0_rotations.append(natural)
    q0_scores = _mean_by_epoch(q0_rotations, q0_epochs)
    q0_epoch = _select_natural(q0_scores, tie)
    result = {
        Q0: _method_selection_record(Q0, q0_epoch, q0_scores),
    }

    head_epochs = _candidate_epochs(config, CROSS)
    for method in (CROSS, DIRECT, RANK8, GROUPDRO, AGREEMENT):
        rotations: list[Mapping[int, float]] = []
        relation_rotations: list[Mapping[int, tuple[float, float]]] = []
        for held in source_events:
            natural, relation = _rotation_scores(
                config,
                data,
                outer_event=outer_event,
                held_source_event=held,
                method=method,
                seed=seed,
                epochs=head_epochs,
                selected_q0_epoch=q0_epoch if method == RANK8 else None,
            )
            rotations.append(natural)
            relation_rotations.append(relation)
        scores = _mean_by_epoch(rotations, head_epochs)
        worst: dict[int, float] | None = None
        if method == GROUPDRO:
            worst = {
                epoch: max(
                    value
                    for rotation in relation_rotations
                    for value in rotation[epoch]
                )
                for epoch in head_epochs
            }
            selected_epoch = _select_groupdro(scores, worst, tie)
        elif method == RANK8:
            q0_selected_score = q0_scores[q0_epoch]
            eligible = {
                epoch: score
                for epoch, score in scores.items()
                if q0_selected_score - score >= gate
            }
            selected_epoch = 0 if not eligible else _select_natural(eligible, tie)
        else:
            selected_epoch = _select_natural(scores, tie)
        result[method] = _method_selection_record(
            method,
            selected_epoch,
            scores,
            worst_relation=worst,
            q0_score=q0_scores[q0_epoch] if method == RANK8 else None,
        )
    return result


def run_source_selection(
    config: Mapping[str, Any], data_by_task: Mapping[str, TaskData]
) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    for task in config["tasks"]:
        data = data_by_task[task]
        tasks[task] = {
            event: select_source_cell(config, data, event)
            for event in data.event_names
        }
    return {
        "schema_version": 1,
        "selection_seed": int(config["selection"]["seed"]),
        "nll_tie": float(config["selection"]["nll_tie"]),
        "rank8_gate": float(config["selection"]["rank8_gate"]),
        "tasks": tasks,
    }


def selected_epoch_map_from_run(run: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce a scored selection run to the compact reported-epoch schema."""

    return {
        "schema_version": 1,
        "tasks": {
            task: {
                event: {
                    method: int(record["selected_epoch"])
                    for method, record in methods.items()
                }
                for event, methods in events.items()
            }
            for task, events in run["tasks"].items()
        },
    }


def _strict_probabilities(log_probs: Tensor) -> np.ndarray:
    """Convert normalized log probabilities to positive normalized FP32 arrays."""

    raw = log_probs.detach().to(torch.float64).cpu().numpy()
    floor = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    probabilities = np.exp(np.maximum(raw, np.log(floor)))
    flat = probabilities.reshape(len(probabilities), -1)
    flat /= flat.sum(axis=1, keepdims=True)
    probabilities = flat.reshape(probabilities.shape).astype(np.float32)
    if (
        probabilities.dtype != np.float32
        or not np.isfinite(probabilities).all()
        or not (probabilities > 0).all()
    ):
        raise FloatingPointError("prediction probabilities must be finite positive FP32")
    sums = probabilities.reshape(len(probabilities), -1).sum(axis=1, dtype=np.float64)
    if not np.allclose(sums, 1.0, atol=2e-6, rtol=0.0):
        raise FloatingPointError("prediction rows are not normalized")
    return probabilities


@torch.no_grad()
def _predict_model(model: nn.Module, target: TensorSplit, method: str) -> np.ndarray:
    model.eval()
    output = model(target.text, target.image)
    key = "class_log_probs" if method == AGREEMENT else "joint_log_probs"
    return _strict_probabilities(output[key])


def refit_outer_cell(
    config: Mapping[str, Any],
    selected_epochs: Mapping[str, Any],
    data: TaskData,
    outer_event: str,
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Refit all six heads on six events, then predict the untouched seventh."""

    if seed not in tuple(int(value) for value in config["outer"]["seeds"]):
        raise ValueError("seed is outside the reported outer-seed set")
    source_events = [event for event in data.event_names if event != outer_event]
    train = data.split_for_events(source_events)
    target = data.split_for_events([outer_event])
    expected = tuple(data.event_names.index(event) for event in source_events)
    cell_epochs = selected_epochs["tasks"][data.task][outer_event]
    settings = fit_settings(config)
    predictions: dict[str, np.ndarray] = {}

    q0_epoch = int(cell_epochs[Q0])
    q0 = _new_model(config, data, Q0, seed)
    assert isinstance(q0, UnaryProduct)
    q0_fit = fit_checkpoints(
        q0,
        train,
        method=Q0,
        expected_events=expected,
        checkpoint_epochs=(q0_epoch,),
        settings=settings,
    )
    _load_checkpoint(q0, q0_fit.checkpoints[q0_epoch])
    predictions[OUTPUT_NAMES[Q0]] = _predict_model(q0, target, Q0)

    for method in (CROSS, DIRECT, RANK8, GROUPDRO, AGREEMENT):
        epoch = int(cell_epochs[method])
        if method == RANK8 and epoch == 0:
            predictions[OUTPUT_NAMES[method]] = predictions[OUTPUT_NAMES[Q0]].copy()
            continue
        if epoch <= 0:
            raise ValueError(f"selected epoch for {method} must be positive")
        model = _new_model(
            config,
            data,
            method,
            seed,
            anchor=q0 if method == RANK8 else None,
            source=train if method == RANK8 else None,
            expected_events=expected if method == RANK8 else None,
        )
        fitted = fit_checkpoints(
            model,
            train,
            method=method,
            expected_events=expected,
            checkpoint_epochs=(epoch,),
            settings=settings,
        )
        _load_checkpoint(model, fitted.checkpoints[epoch])
        predictions[OUTPUT_NAMES[method]] = _predict_model(model, target, method)

    expected_keys = {OUTPUT_NAMES[method] for method in METHODS}
    if set(predictions) != expected_keys:
        raise RuntimeError("prediction cell is incomplete")
    return data.sample_ids_for_event(outer_event), predictions


def prediction_path(
    output_dir: str | Path, task: str, outer_event: str, seed: int
) -> Path:
    return Path(output_dir) / task / outer_event / f"seed_{seed}.npz"


def write_prediction_cell(
    path: str | Path,
    sample_ids: np.ndarray,
    predictions: Mapping[str, np.ndarray],
) -> None:
    """Write the label-blind interchange artifact consumed by score.py."""

    path = Path(path)
    ids = np.asarray(sample_ids, dtype=str)
    if (
        ids.ndim != 1
        or len(ids) == 0
        or (np.char.str_len(ids) == 0).any()
        or len(set(ids.tolist())) != len(ids)
    ):
        raise ValueError("prediction sample_ids must be a unique nonempty vector")
    required = {OUTPUT_NAMES[method] for method in METHODS}
    if set(predictions) != required:
        raise ValueError("prediction mapping must contain exactly the six reported heads")
    n = len(ids)
    q0_shape = predictions[OUTPUT_NAMES[Q0]].shape
    if len(q0_shape) != 3 or q0_shape[0] != n or q0_shape[1] != q0_shape[2]:
        raise ValueError("q0 predictions must have shape N x K x K")
    k = q0_shape[1]
    for name, probabilities in predictions.items():
        if probabilities.dtype != np.float32 or len(probabilities) != n:
            raise ValueError(f"{name} predictions have invalid dtype or row count")
        expected_shape = (
            (n, k)
            if name == OUTPUT_NAMES[AGREEMENT]
            else (n, k, k)
        )
        if probabilities.shape != expected_shape:
            raise ValueError(
                f"{name} predictions have shape {probabilities.shape}, "
                f"expected {expected_shape}"
            )
        if not np.isfinite(probabilities).all() or not (probabilities > 0).all():
            raise ValueError(f"{name} probabilities must be finite and positive")
        sums = probabilities.reshape(n, -1).sum(axis=1, dtype=np.float64)
        if not np.allclose(sums, 1.0, atol=2e-6, rtol=0.0):
            raise ValueError(f"{name} predictions are not normalized")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sample_ids=ids, **predictions)


def configured_device(config: Mapping[str, Any], override: str | None) -> torch.device:
    return resolve_device(str(override or config["outer"]["device"]))
