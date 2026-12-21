"""Deterministic full-batch fitting for the reported frozen-feature heads."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .models import AGREEMENT, GROUPDRO, Q0


@dataclass(frozen=True)
class FitSettings:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    gradient_clip: float = 5.0
    group_dro_step_size: float = 0.01
    group_dro_adjustment: float = 0.0

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid AdamW learning rate or weight decay")
        if (
            len(self.betas) != 2
            or not 0 <= self.betas[0] < 1
            or not 0 <= self.betas[1] < 1
            or self.epsilon <= 0
            or self.gradient_clip <= 0
        ):
            raise ValueError("invalid AdamW or gradient-clipping settings")
        if self.group_dro_step_size <= 0 or self.group_dro_adjustment != 0:
            raise ValueError("the reported GroupDRO step is positive and adjustment is zero")


@dataclass(frozen=True)
class TensorSplit:
    text: Tensor
    image: Tensor
    y_text: Tensor
    y_image: Tensor
    event_index: Tensor

    def __post_init__(self) -> None:
        n = len(self.text)
        if n == 0 or self.text.ndim != 2 or self.image.ndim != 2:
            raise ValueError("features must be nonempty rank-two tensors")
        if len(self.image) != n:
            raise ValueError("text and image row counts differ")
        if self.text.dtype != torch.float32 or self.image.dtype != torch.float32:
            raise TypeError("frozen features must be FP32")
        if self.text.device != self.image.device:
            raise ValueError("feature tensors must share a device")
        for name, value in (
            ("y_text", self.y_text),
            ("y_image", self.y_image),
            ("event_index", self.event_index),
        ):
            if value.shape != (n,) or value.dtype != torch.long:
                raise TypeError(f"{name} must be a length-N torch.long tensor")
            if value.device != self.text.device:
                raise ValueError("all split tensors must share a device")
            if (value < 0).any():
                raise ValueError(f"{name} contains a negative index")
        if not torch.isfinite(self.text).all() or not torch.isfinite(self.image).all():
            raise ValueError("features must be finite")

    def subset(self, rows: Tensor) -> "TensorSplit":
        if rows.dtype not in (torch.bool, torch.long):
            raise TypeError("subset rows must be a boolean mask or long indices")
        return TensorSplit(
            self.text[rows],
            self.image[rows],
            self.y_text[rows],
            self.y_image[rows],
            self.event_index[rows],
        )

    def agreement_only(self) -> "TensorSplit":
        return self.subset(self.y_text.eq(self.y_image))


@dataclass(frozen=True)
class FitResult:
    """Only states needed for candidate evaluation; no trajectory log."""

    checkpoints: dict[int, dict[str, Tensor]]
    final_adversary: Tensor | None


def set_deterministic_seed(seed: int) -> None:
    """Reset every RNG immediately before constructing a reported head."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _expected_events(split: TensorSplit, expected: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(value) for value in expected)
    if not result or len(result) != len(set(result)) or min(result) < 0:
        raise ValueError("expected events must be unique non-negative indices")
    observed = set(torch.unique(split.event_index).detach().cpu().tolist())
    if observed != set(result):
        raise ValueError(
            f"split event set {sorted(observed)} differs from expected {sorted(result)}"
        )
    return result


def _event_risks(
    losses: Tensor, event_index: Tensor, expected: Sequence[int]
) -> Tensor:
    if losses.ndim != 1 or losses.shape != event_index.shape:
        raise ValueError("losses and event indices must be matching vectors")
    values: list[Tensor] = []
    for event in expected:
        mask = event_index.eq(int(event))
        if not mask.any():
            raise ValueError(f"event {event} has no rows")
        values.append(losses[mask].mean())
    return torch.stack(values)


def source_event_balanced_feature_means(
    split: TensorSplit, expected_events: Sequence[int]
) -> tuple[Tensor, Tensor]:
    """Mean rows within each source event, then mean source events equally."""

    expected = _expected_events(split, expected_events)
    text = torch.stack(
        [split.text[split.event_index.eq(event)].mean(0) for event in expected]
    ).mean(0)
    image = torch.stack(
        [split.image[split.event_index.eq(event)].mean(0) for event in expected]
    ).mean(0)
    return text, image


def selected_joint_nll(model: nn.Module, split: TensorSplit) -> Tensor:
    output = model(split.text, split.image)
    log_probs = output.get("joint_log_probs")
    if log_probs is None or log_probs.ndim != 3:
        raise ValueError("joint model did not return joint_log_probs")
    rows = torch.arange(len(split.text), device=split.text.device)
    losses = -log_probs[rows, split.y_text, split.y_image]
    if losses.dtype != torch.float32 or not torch.isfinite(losses).all():
        raise FloatingPointError("joint NLL is not finite FP32")
    return losses


def selected_agreement_nll(model: nn.Module, split: TensorSplit) -> Tensor:
    if not split.y_text.eq(split.y_image).all():
        raise ValueError("agreement-head losses require agreement rows only")
    output = model(split.text, split.image)
    log_probs = output.get("class_log_probs")
    if log_probs is None or log_probs.ndim != 2:
        raise ValueError("agreement model did not return class_log_probs")
    rows = torch.arange(len(split.text), device=split.text.device)
    losses = -log_probs[rows, split.y_text]
    if losses.dtype != torch.float32 or not torch.isfinite(losses).all():
        raise FloatingPointError("agreement-head NLL is not finite FP32")
    return losses


def _q0_objective(
    model: nn.Module, split: TensorSplit, expected: Sequence[int]
) -> Tensor:
    output = model(split.text, split.image)
    rows = torch.arange(len(split.text), device=split.text.device)
    text_loss = -output["text_log_probs"][rows, split.y_text]
    image_loss = -output["image_log_probs"][rows, split.y_image]
    event_modality = []
    for event in expected:
        mask = split.event_index.eq(event)
        event_modality.append(
            torch.stack((text_loss[mask].mean(), image_loss[mask].mean()))
        )
    # This is the reported q0 source objective: equal events and modalities.
    return torch.stack(event_modality).mean()


def event_relation_risks(
    losses: Tensor, split: TensorSplit, expected_events: Sequence[int]
) -> Tensor:
    """Return source-event x {agreement, disagreement} natural-row risks."""

    expected = _expected_events(split, expected_events)
    agreement = split.y_text.eq(split.y_image)
    risks = []
    for event in expected:
        event_mask = split.event_index.eq(event)
        for relation, relation_mask in (
            ("agreement", agreement),
            ("disagreement", ~agreement),
        ):
            mask = event_mask & relation_mask
            if not mask.any():
                raise ValueError(f"event {event} has no {relation} rows")
            risks.append(losses[mask].mean())
    return torch.stack(risks)


def _cpu_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def fit_checkpoints(
    model: nn.Module,
    train: TensorSplit,
    *,
    method: str,
    expected_events: Sequence[int],
    checkpoint_epochs: Sequence[int],
    settings: FitSettings = FitSettings(),
) -> FitResult:
    """Run one fixed trajectory and retain exactly the requested epochs."""

    expected = _expected_events(train, expected_events)
    checkpoints_requested = tuple(int(epoch) for epoch in checkpoint_epochs)
    if (
        not checkpoints_requested
        or len(checkpoints_requested) != len(set(checkpoints_requested))
        or min(checkpoints_requested) < 0
    ):
        raise ValueError("checkpoint epochs must be unique non-negative integers")
    checkpoints_requested = tuple(sorted(checkpoints_requested))

    fit_train = train.agreement_only() if method == AGREEMENT else train
    if method == AGREEMENT:
        _expected_events(fit_train, expected)

    named_trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_trainable:
        raise ValueError("model has no trainable parameters")
    if any(parameter.dtype != torch.float32 for _, parameter in named_trainable):
        raise TypeError("all trainable parameters must be FP32")
    frozen_before = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in named_trainable],
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        betas=settings.betas,
        eps=settings.epsilon,
    )

    if method == GROUPDRO:
        group_count = 2 * len(expected)
        adversary_log = torch.full(
            (group_count,),
            -float(np.log(group_count)),
            dtype=torch.float64,
            device=train.text.device,
        )
    else:
        adversary_log = None

    checkpoints: dict[int, dict[str, Tensor]] = {}
    if 0 in checkpoints_requested:
        checkpoints[0] = _cpu_state_dict(model)

    for epoch in range(1, max(checkpoints_requested) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if method == Q0:
            objective = _q0_objective(model, fit_train, expected)
        elif method == AGREEMENT:
            losses = selected_agreement_nll(model, fit_train)
            objective = _event_risks(losses, fit_train.event_index, expected).mean()
        else:
            losses = selected_joint_nll(model, fit_train)
            if method == GROUPDRO:
                group_risks = event_relation_risks(losses, fit_train, expected)
                assert adversary_log is not None
                with torch.no_grad():
                    adjusted = group_risks.detach().to(torch.float64)
                    adversary_log = torch.log_softmax(
                        adversary_log + settings.group_dro_step_size * adjusted,
                        dim=0,
                    )
                objective = torch.dot(
                    group_risks, adversary_log.exp().to(group_risks.dtype)
                )
            else:
                objective = _event_risks(
                    losses, fit_train.event_index, expected
                ).mean()
        if objective.dtype != torch.float32 or not torch.isfinite(objective):
            raise FloatingPointError("training objective is not finite FP32")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for _, parameter in named_trainable],
            settings.gradient_clip,
            error_if_nonfinite=True,
        )
        if any(
            parameter.grad is None or not torch.isfinite(parameter.grad).all()
            for _, parameter in named_trainable
        ):
            raise FloatingPointError("a trainable parameter has an invalid gradient")
        optimizer.step()
        if any(
            not torch.isfinite(parameter).all() for parameter in model.parameters()
        ):
            raise FloatingPointError("a model parameter became non-finite")
        if epoch in checkpoints_requested:
            checkpoints[epoch] = _cpu_state_dict(model)

    named_parameters = dict(model.named_parameters())
    for name, expected_value in frozen_before.items():
        observed = named_parameters[name]
        if observed.grad is not None or not torch.equal(
            observed.detach().cpu(), expected_value
        ):
            raise RuntimeError(f"frozen parameter changed during fitting: {name}")
    if tuple(checkpoints) != checkpoints_requested:
        raise RuntimeError("fixed-checkpoint trajectory is incomplete")
    return FitResult(
        checkpoints=checkpoints,
        final_adversary=(
            None if adversary_log is None else adversary_log.detach().cpu().clone()
        ),
    )


@torch.no_grad()
def joint_validation_scores(
    model: nn.Module, validation: TensorSplit
) -> tuple[float, tuple[float, float]]:
    """Natural joint NLL and agreement/disagreement NLL for one event."""

    model.eval()
    output = model(validation.text, validation.image)
    raw = output.get("joint_log_probs")
    if raw is None or raw.ndim != 3 or not torch.isfinite(raw).all():
        raise FloatingPointError("validation joint log probabilities are invalid")
    values = raw.detach().cpu().double().contiguous()
    normalizer = torch.logsumexp(values.flatten(1), dim=1)
    if float(normalizer.abs().max()) > 1e-5:
        raise FloatingPointError("validation joint predictions are not normalized")
    logs = (values - normalizer[:, None, None]).numpy()
    y_text = validation.y_text.detach().cpu().numpy()
    y_image = validation.y_image.detach().cpu().numpy()
    losses = -logs[np.arange(len(logs)), y_text, y_image]
    agreement = y_text == y_image
    if not agreement.any() or agreement.all():
        raise ValueError("validation event needs both relation groups")
    return (
        float(losses.mean()),
        (float(losses[agreement].mean()), float(losses[~agreement].mean())),
    )


@torch.no_grad()
def agreement_validation_score(model: nn.Module, validation: TensorSplit) -> float:
    model.eval()
    agreed = validation.agreement_only()
    output = model(agreed.text, agreed.image)
    raw = output.get("class_log_probs")
    if raw is None or raw.ndim != 2 or not torch.isfinite(raw).all():
        raise FloatingPointError("validation class log probabilities are invalid")
    values = raw.detach().cpu().double().contiguous()
    normalizer = torch.logsumexp(values, dim=1)
    if float(normalizer.abs().max()) > 1e-5:
        raise FloatingPointError("validation class predictions are not normalized")
    logs = (values - normalizer[:, None]).numpy()
    labels = agreed.y_text.detach().cpu().numpy()
    losses = -logs[np.arange(len(logs)), labels]
    return float(losses.mean())
