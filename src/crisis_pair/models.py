"""Frozen-feature prediction heads used in the reported experiments.

Every joint model returns ``joint_log_probs`` with axes
``[row, text_label, image_label]``.  CLIP is never part of these modules: the
inputs are fixed, precomputed feature vectors.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F


Q0 = "q0"
CROSS = "cross_conditioned_natural_erm"
DIRECT = "direct_joint_natural_erm"
RANK8 = "anchored_rank8_natural_erm"
GROUPDRO = "direct_joint_event_relation_groupdro"
AGREEMENT = "agreed_fusion_natural_erm"

JOINT_METHODS = (Q0, CROSS, DIRECT, RANK8, GROUPDRO)
METHODS = (*JOINT_METHODS, AGREEMENT)
OUTPUT_NAMES = {
    Q0: "q0",
    CROSS: "cross",
    DIRECT: "direct",
    RANK8: "rank8",
    GROUPDRO: "groupdro",
    AGREEMENT: "agreement_head",
}


def _positive_int(name: str, value: int, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_features(
    text: Tensor, image: Tensor, text_dim: int, image_dim: int
) -> None:
    if text.ndim != 2 or image.ndim != 2:
        raise ValueError("text and image features must be rank-two tensors")
    if text.shape != (image.shape[0], text_dim) or image.shape[1] != image_dim:
        raise ValueError(
            "feature axes disagree with the model: "
            f"text={tuple(text.shape)}, image={tuple(image.shape)}"
        )
    if not text.is_floating_point() or not image.is_floating_point():
        raise TypeError("features must be floating point")
    if not torch.isfinite(text).all() or not torch.isfinite(image).all():
        raise ValueError("features must be finite")


def _joint_output(joint_log_probs: Tensor, **extra: Tensor) -> dict[str, Tensor]:
    if (
        joint_log_probs.ndim != 3
        or joint_log_probs.shape[1] != joint_log_probs.shape[2]
        or not torch.isfinite(joint_log_probs).all()
    ):
        raise FloatingPointError("joint_log_probs must be a finite N x K x K tensor")
    text_log_probs = torch.logsumexp(joint_log_probs, dim=2)
    image_log_probs = torch.logsumexp(joint_log_probs, dim=1)
    return {
        "joint_log_probs": joint_log_probs,
        "text_log_probs": text_log_probs,
        "image_log_probs": image_log_probs,
        **extra,
    }


class TwoLayerMLP(nn.Module):
    """Linear--GELU--Dropout--Linear head."""

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        _positive_int("input_dim", input_dim)
        _positive_int("hidden_dim", hidden_dim)
        _positive_int("output_dim", output_dim)
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


class UnaryProduct(nn.Module):
    """Independent text-only and image-only classifiers (reported q0)."""

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.text_dim = _positive_int("text_dim", text_dim)
        self.image_dim = _positive_int("image_dim", image_dim)
        self.num_classes = _positive_int("num_classes", num_classes, 2)
        self.text_head = TwoLayerMLP(
            self.text_dim, hidden_dim, self.num_classes, dropout
        )
        self.image_head = TwoLayerMLP(
            self.image_dim, hidden_dim, self.num_classes, dropout
        )

    def forward(self, text: Tensor, image: Tensor) -> dict[str, Tensor]:
        _validate_features(text, image, self.text_dim, self.image_dim)
        text_logits = self.text_head(text)
        image_logits = self.image_head(image)
        text_log_probs = F.log_softmax(text_logits, dim=1)
        image_log_probs = F.log_softmax(image_logits, dim=1)
        joint = text_log_probs.unsqueeze(2) + image_log_probs.unsqueeze(1)
        return _joint_output(
            joint, text_logits=text_logits, image_logits=image_logits
        )


class CrossConditionedDualHeadProduct(nn.Module):
    """Two fused-input marginal heads whose outputs form a product joint."""

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.text_dim = _positive_int("text_dim", text_dim)
        self.image_dim = _positive_int("image_dim", image_dim)
        self.num_classes = _positive_int("num_classes", num_classes, 2)
        fused_dim = self.text_dim + self.image_dim
        self.text_head = TwoLayerMLP(
            fused_dim, hidden_dim, self.num_classes, dropout
        )
        self.image_head = TwoLayerMLP(
            fused_dim, hidden_dim, self.num_classes, dropout
        )

    def forward(self, text: Tensor, image: Tensor) -> dict[str, Tensor]:
        _validate_features(text, image, self.text_dim, self.image_dim)
        fused = torch.cat((text, image), dim=1)
        text_logits = self.text_head(fused)
        image_logits = self.image_head(fused)
        joint = F.log_softmax(text_logits, dim=1).unsqueeze(2) + F.log_softmax(
            image_logits, dim=1
        ).unsqueeze(1)
        return _joint_output(
            joint, text_logits=text_logits, image_logits=image_logits
        )


class DirectJointMLP(nn.Module):
    """Unconstrained fused-input classifier over the K-squared label pairs."""

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.text_dim = _positive_int("text_dim", text_dim)
        self.image_dim = _positive_int("image_dim", image_dim)
        self.num_classes = _positive_int("num_classes", num_classes, 2)
        self.joint_head = TwoLayerMLP(
            self.text_dim + self.image_dim,
            hidden_dim,
            self.num_classes * self.num_classes,
            dropout,
        )

    def forward(self, text: Tensor, image: Tensor) -> dict[str, Tensor]:
        _validate_features(text, image, self.text_dim, self.image_dim)
        logits = self.joint_head(torch.cat((text, image), dim=1)).reshape(
            -1, self.num_classes, self.num_classes
        )
        joint = F.log_softmax(logits.flatten(1), dim=1).reshape_as(logits)
        return _joint_output(joint, joint_logits=logits)


class GroupDRODirectJointMLP(DirectJointMLP):
    """Direct joint architecture tagged for event-by-relation GroupDRO."""


class _FrozenAnchorEnergy(nn.Module):
    def __init__(self, anchor: UnaryProduct) -> None:
        super().__init__()
        if not isinstance(anchor, UnaryProduct):
            raise TypeError("the rank-8 anchor must be a fitted UnaryProduct")
        self.anchor = deepcopy(anchor).eval()
        self.anchor.requires_grad_(False)
        self.num_classes = anchor.num_classes

    def train(self, mode: bool = True) -> "_FrozenAnchorEnergy":
        super().train(mode)
        self.anchor.eval()
        return self

    def _anchor_joint(self, text: Tensor, image: Tensor) -> Tensor:
        with torch.no_grad():
            output = self.anchor(text, image)
        if not isinstance(output, Mapping) or "joint_log_probs" not in output:
            raise TypeError("anchor must return joint_log_probs")
        return output["joint_log_probs"]

    @staticmethod
    def _tilt(anchor_joint: Tensor, energy: Tensor) -> Tensor:
        if energy.shape != anchor_joint.shape:
            raise ValueError("anchor and energy tensors must have the same shape")
        anchor_flat = anchor_joint.flatten(1)
        tilted_flat = (anchor_joint + energy).flatten(1)
        delta = torch.logsumexp(tilted_flat, dim=1) - torch.logsumexp(
            anchor_flat, dim=1
        )
        # Computing only the change in normalizer preserves q0 exactly at zero.
        return (tilted_flat - delta.unsqueeze(1)).reshape_as(anchor_joint)


class LowRankAnchoredRelationalEnergy(_FrozenAnchorEnergy):
    """Rank-8 centered bilinear residual on a frozen selected q0 anchor."""

    def __init__(
        self,
        anchor: UnaryProduct,
        text_dim: int,
        image_dim: int,
        *,
        text_mean: Tensor,
        image_mean: Tensor,
        rank: int = 8,
    ) -> None:
        super().__init__(anchor)
        self.text_dim = _positive_int("text_dim", text_dim)
        self.image_dim = _positive_int("image_dim", image_dim)
        self.rank = _positive_int("rank", rank)
        if anchor.text_dim != self.text_dim or anchor.image_dim != self.image_dim:
            raise ValueError("anchor and residual feature dimensions differ")
        for name, value, dim in (
            ("text_mean", text_mean, self.text_dim),
            ("image_mean", image_mean, self.image_dim),
        ):
            if value.shape != (dim,) or value.dtype != torch.float32:
                raise ValueError(f"{name} must be an FP32 vector of length {dim}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
        self.register_buffer("text_mean", text_mean.detach().clone())
        self.register_buffer("image_mean", image_mean.detach().clone())
        self.text_projection = nn.Linear(self.text_dim, self.rank, bias=False)
        self.image_projection = nn.Linear(self.image_dim, self.rank, bias=False)
        self.pair_weight = nn.Parameter(
            torch.zeros(self.num_classes, self.num_classes, self.rank)
        )
        self.pair_bias = nn.Parameter(
            torch.zeros(self.num_classes, self.num_classes)
        )

    def forward(self, text: Tensor, image: Tensor) -> dict[str, Tensor]:
        _validate_features(text, image, self.text_dim, self.image_dim)
        anchor_joint = self._anchor_joint(text, image)
        relation = self.text_projection(text - self.text_mean) * self.image_projection(
            image - self.image_mean
        )
        energy = torch.einsum("nr,ijr->nij", relation, self.pair_weight)
        energy = energy + self.pair_bias.unsqueeze(0)
        joint = self._tilt(anchor_joint, energy)
        return _joint_output(
            joint,
            anchor_joint_log_probs=anchor_joint,
            energy=energy,
            relation=relation,
        )


class AgreementHead(nn.Module):
    """Fused K-way classifier fitted only on text/image agreement rows."""

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.text_dim = _positive_int("text_dim", text_dim)
        self.image_dim = _positive_int("image_dim", image_dim)
        self.num_classes = _positive_int("num_classes", num_classes, 2)
        self.class_head = TwoLayerMLP(
            self.text_dim + self.image_dim,
            hidden_dim,
            self.num_classes,
            dropout,
        )

    def forward(self, text: Tensor, image: Tensor) -> dict[str, Tensor]:
        _validate_features(text, image, self.text_dim, self.image_dim)
        logits = self.class_head(torch.cat((text, image), dim=1))
        return {"class_logits": logits, "class_log_probs": F.log_softmax(logits, 1)}


def build_model(
    method: str,
    text_dim: int,
    image_dim: int,
    num_classes: int,
    *,
    hidden_dim: int = 256,
    dropout: float = 0.0,
    rank: int = 8,
    anchor: UnaryProduct | None = None,
    text_mean: Tensor | None = None,
    image_mean: Tensor | None = None,
) -> nn.Module:
    """Construct one reported head after its random seed has been reset."""

    common = dict(
        text_dim=text_dim,
        image_dim=image_dim,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    if method == Q0:
        return UnaryProduct(**common)
    if method == CROSS:
        return CrossConditionedDualHeadProduct(**common)
    if method == DIRECT:
        return DirectJointMLP(**common)
    if method == GROUPDRO:
        return GroupDRODirectJointMLP(**common)
    if method == AGREEMENT:
        return AgreementHead(**common)
    if method == RANK8:
        if anchor is None or text_mean is None or image_mean is None:
            raise ValueError("rank-8 construction requires q0 and source feature means")
        return LowRankAnchoredRelationalEnergy(
            anchor,
            text_dim,
            image_dim,
            text_mean=text_mean,
            image_mean=image_mean,
            rank=rank,
        )
    raise ValueError(f"unknown method: {method}")
