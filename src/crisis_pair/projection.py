"""Label-blind minimum-KL controls used by the native-pair evaluation.

For every input row, the functions in this module compute the forward
information projection

    argmin_Q D_KL(Q || P)

of a strictly positive raw joint forecast ``P``.  The first constraint set
matches the row and column marginals of ``q0``.  The second additionally
matches ``q0``'s diagonal (agreement) mass.  Both controls start independently
from the same raw forecast, operate in float64 log space, and never inspect a
label or a loss.

The cyclic row/column/(optional) relation scaling schedule is the one used for
the reported experiment: at least 4,096 cycles, followed by deterministic
4,096-cycle polishing blocks for unconverged rows, with a 262,144-cycle cap.
There is no clipping, smoothing, probability floor, alternate solver, or
per-example fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray


MARGINAL_CONTROL: Final = "q0_marginal_kl_projection"
MARGINAL_AND_TRACE_CONTROL: Final = "q0_marginal_and_trace_kl_projection"
PROJECTION_MINIMUM_CYCLES: Final = 4096
PROJECTION_POLISH_BLOCK_CYCLES: Final = 4096
PROJECTION_MAXIMUM_CYCLES: Final = 262144
PROJECTION_INTERNAL_CONVERGENCE_TOLERANCE: Final = 1e-10
PROBABILITY_RESIDUAL_TOLERANCE: Final = 1e-6
K2_Q0_REPRODUCTION_TOLERANCE: Final = 1e-6
FORWARD_KL_DIRECTION: Final = "D_KL(Q||P)"

FloatArray = NDArray[np.float64]


class ProjectionError(RuntimeError):
    """Raised when a projection input or numerical check is invalid."""


@dataclass(frozen=True)
class ProjectionDiagnostics:
    control: str
    minimum_cycles_completed: int
    maximum_cycles_completed: int
    row_max_abs_probability_residual: float
    column_max_abs_probability_residual: float
    normalization_max_abs_probability_residual: float
    trace_max_abs_probability_residual: float | None
    active_row_convergence_used: bool
    minimum_cycles: int = PROJECTION_MINIMUM_CYCLES
    polish_block_cycles: int = PROJECTION_POLISH_BLOCK_CYCLES
    maximum_cycles: int = PROJECTION_MAXIMUM_CYCLES
    internal_convergence_tolerance: float = PROJECTION_INTERNAL_CONVERGENCE_TOLERANCE
    forward_kl_direction: str = FORWARD_KL_DIRECTION
    probability_floor_used: bool = False
    fallback_used: bool = False

    @property
    def cycles_completed(self) -> int:
        return self.maximum_cycles_completed

    @property
    def marginal_max_abs_probability_residual(self) -> float:
        return max(
            self.row_max_abs_probability_residual,
            self.column_max_abs_probability_residual,
        )

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["cycles_completed"] = self.cycles_completed
        result["marginal_max_abs_probability_residual"] = (
            self.marginal_max_abs_probability_residual
        )
        return result


@dataclass(frozen=True)
class ProjectionResult:
    joint_log_probs: FloatArray
    diagnostics: ProjectionDiagnostics

    @property
    def joint_probs(self) -> FloatArray:
        result = np.exp(self.joint_log_probs)
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class ProjectionControls:
    marginal_only: ProjectionResult
    marginal_and_trace: ProjectionResult


@dataclass(frozen=True)
class _Targets:
    row_log: FloatArray
    column_log: FloatArray
    trace_log: FloatArray
    off_trace_log: FloatArray
    row_prob: FloatArray
    column_prob: FloatArray
    trace_prob: FloatArray


def _logsumexp(
    value: FloatArray,
    *,
    axis: int | tuple[int, ...],
    keepdims: bool = False,
) -> FloatArray:
    maximum = np.max(value, axis=axis, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ProjectionError("log-sum-exp received a non-finite state")
    shifted = np.sum(np.exp(value - maximum), axis=axis, keepdims=True)
    if not np.isfinite(shifted).all() or np.any(shifted <= 0.0):
        raise ProjectionError("log-sum-exp produced an invalid sum")
    result = maximum + np.log(shifted)
    if not keepdims:
        result = np.squeeze(result, axis=axis)
    return np.asarray(result, dtype=np.float64)


def _normalize(value: FloatArray) -> FloatArray:
    result = value - _logsumexp(value, axis=(1, 2), keepdims=True)
    if not np.isfinite(result).all() or np.any(np.exp(result) == 0.0):
        raise ProjectionError("joint log probabilities are not strictly positive")
    return np.asarray(result, dtype=np.float64)


def canonicalize_joint_log_probs(
    value: np.ndarray, *, name: str = "joint_log_probs"
) -> FloatArray:
    """Validate and globally normalize a nonempty ``(N,K,K)`` log tensor."""

    array = np.asarray(value, dtype=np.float64)
    if (
        array.ndim != 3
        or array.shape[0] == 0
        or array.shape[1] < 2
        or array.shape[1] != array.shape[2]
        or not np.isfinite(array).all()
    ):
        raise ProjectionError(f"{name} must be finite with shape (N,K,K), K>=2")
    result = np.ascontiguousarray(_normalize(array), dtype=np.float64)
    result.setflags(write=False)
    return result


def probabilities_to_log_probs(
    value: np.ndarray, *, name: str = "joint_probabilities", tolerance: float = 2e-6
) -> FloatArray:
    """Convert a positive, normalized probability tensor without flooring it."""

    probability = np.asarray(value, dtype=np.float64)
    if (
        probability.ndim != 3
        or probability.shape[0] == 0
        or probability.shape[1] < 2
        or probability.shape[1] != probability.shape[2]
        or not np.isfinite(probability).all()
        or np.any(probability <= 0.0)
    ):
        raise ProjectionError(f"{name} must be a finite, strictly positive (N,K,K) tensor")
    totals = probability.sum(axis=(1, 2))
    if np.max(np.abs(totals - 1.0)) > tolerance:
        raise ProjectionError(f"{name} rows are not normalized within {tolerance:g}")
    return canonicalize_joint_log_probs(np.log(probability), name=name)


def fixed_marginal_trace_bounds(
    row_log_probs: np.ndarray, column_log_probs: np.ndarray
) -> tuple[FloatArray, FloatArray]:
    """Return the sharp trace interval used to check the q0 target."""

    row = np.asarray(row_log_probs, dtype=np.float64)
    column = np.asarray(column_log_probs, dtype=np.float64)
    if row.ndim != 2 or row.shape != column.shape or row.shape[1] < 2:
        raise ProjectionError("marginals must have matching shape (N,K)")
    if np.max(np.abs(_logsumexp(row, axis=1))) > 1e-12 or np.max(
        np.abs(_logsumexp(column, axis=1))
    ) > 1e-12:
        raise ProjectionError("log marginals must already be normalized")
    r = np.exp(row)
    c = np.exp(column)
    lower = np.maximum(0.0, np.max(r + c - 1.0, axis=1))
    upper = np.sum(np.minimum(r, c), axis=1)
    if np.any(lower >= upper):
        raise ProjectionError("marginals have no interior trace interval")
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def _targets(q0: FloatArray) -> _Targets:
    k = q0.shape[1]
    diagonal = np.arange(k)
    off_diagonal = ~np.eye(k, dtype=bool)
    row_log = _logsumexp(q0, axis=2)
    column_log = _logsumexp(q0, axis=1)
    trace_log = _logsumexp(q0[:, diagonal, diagonal], axis=1)
    off_trace_log = _logsumexp(q0[:, off_diagonal], axis=1)
    trace_prob = np.exp(trace_log)
    lower, upper = fixed_marginal_trace_bounds(row_log, column_log)
    if np.any(trace_prob <= lower) or np.any(trace_prob >= upper):
        raise ProjectionError("q0 trace is not in the interior feasible interval")
    return _Targets(
        row_log=row_log,
        column_log=column_log,
        trace_log=trace_log,
        off_trace_log=off_trace_log,
        row_prob=np.exp(row_log),
        column_prob=np.exp(column_log),
        trace_prob=trace_prob,
    )


def _cycles(value: FloatArray, targets: _Targets, *, trace: bool, count: int) -> None:
    k = value.shape[1]
    diagonal = np.arange(k)
    off_diagonal = ~np.eye(k, dtype=bool)
    for _ in range(count):
        value += (targets.row_log - _logsumexp(value, axis=2))[:, :, None]
        value += (targets.column_log - _logsumexp(value, axis=1))[:, None, :]
        if trace:
            diagonal_shift = targets.trace_log - _logsumexp(
                value[:, diagonal, diagonal], axis=1
            )
            off_shift = targets.off_trace_log - _logsumexp(
                value[:, off_diagonal], axis=1
            )
            value += off_shift[:, None, None]
            value[:, diagonal, diagonal] += (diagonal_shift - off_shift)[:, None]


def _subset(targets: _Targets, indices: NDArray[np.int64]) -> _Targets:
    return _Targets(
        row_log=targets.row_log[indices],
        column_log=targets.column_log[indices],
        trace_log=targets.trace_log[indices],
        off_trace_log=targets.off_trace_log[indices],
        row_prob=targets.row_prob[indices],
        column_prob=targets.column_prob[indices],
        trace_prob=targets.trace_prob[indices],
    )


def _residuals(
    value: FloatArray, targets: _Targets, *, trace: bool
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray | None]:
    probability = np.exp(value)
    row = np.max(np.abs(probability.sum(axis=2) - targets.row_prob), axis=1)
    column = np.max(np.abs(probability.sum(axis=1) - targets.column_prob), axis=1)
    normalization = np.abs(probability.sum(axis=(1, 2)) - 1.0)
    trace_error = (
        np.abs(np.trace(probability, axis1=1, axis2=2) - targets.trace_prob)
        if trace
        else None
    )
    return row, column, normalization, trace_error


def _combined(value: FloatArray, targets: _Targets, *, trace: bool) -> FloatArray:
    row, column, normalization, trace_error = _residuals(value, targets, trace=trace)
    parts = [row, column, normalization]
    if trace_error is not None:
        parts.append(trace_error)
    return np.maximum.reduce(parts)


def _project(raw_log_probs: np.ndarray, q0_log_probs: np.ndarray, *, trace: bool) -> ProjectionResult:
    raw = canonicalize_joint_log_probs(raw_log_probs, name="raw_joint_log_probs")
    q0 = canonicalize_joint_log_probs(q0_log_probs, name="q0_joint_log_probs")
    if raw.shape != q0.shape:
        raise ProjectionError("raw and q0 tensors must have the same shape")
    targets = _targets(q0)
    state = np.array(raw, dtype=np.float64, order="C", copy=True)
    _cycles(state, targets, trace=trace, count=PROJECTION_MINIMUM_CYCLES)
    row_cycles = np.full(state.shape[0], PROJECTION_MINIMUM_CYCLES, dtype=np.int64)
    active = np.flatnonzero(
        _combined(_normalize(state), targets, trace=trace)
        > PROJECTION_INTERNAL_CONVERGENCE_TOLERANCE
    )
    polished = bool(active.size)
    while active.size:
        if np.any(row_cycles[active] + PROJECTION_POLISH_BLOCK_CYCLES > PROJECTION_MAXIMUM_CYCLES):
            raise ProjectionError("projection did not converge before the cycle cap")
        active_state = np.array(state[active], dtype=np.float64, order="C", copy=True)
        active_targets = _subset(targets, active)
        _cycles(
            active_state,
            active_targets,
            trace=trace,
            count=PROJECTION_POLISH_BLOCK_CYCLES,
        )
        state[active] = active_state
        row_cycles[active] += PROJECTION_POLISH_BLOCK_CYCLES
        still_active = (
            _combined(_normalize(active_state), active_targets, trace=trace)
            > PROJECTION_INTERNAL_CONVERGENCE_TOLERANCE
        )
        active = active[still_active]

    projected = np.ascontiguousarray(_normalize(state), dtype=np.float64)
    row, column, normalization, trace_error = _residuals(projected, targets, trace=trace)
    checks = [row, column, normalization]
    if trace_error is not None:
        checks.append(trace_error)
    if any(np.max(item) > PROBABILITY_RESIDUAL_TOLERANCE for item in checks):
        raise ProjectionError("projection residual exceeds 1e-6")
    diagnostics = ProjectionDiagnostics(
        control=MARGINAL_AND_TRACE_CONTROL if trace else MARGINAL_CONTROL,
        minimum_cycles_completed=int(np.min(row_cycles)),
        maximum_cycles_completed=int(np.max(row_cycles)),
        row_max_abs_probability_residual=float(np.max(row)),
        column_max_abs_probability_residual=float(np.max(column)),
        normalization_max_abs_probability_residual=float(np.max(normalization)),
        trace_max_abs_probability_residual=(
            None if trace_error is None else float(np.max(trace_error))
        ),
        active_row_convergence_used=polished,
    )
    projected.setflags(write=False)
    result = ProjectionResult(projected, diagnostics)
    if trace and projected.shape[1] == 2:
        error = max_abs_probability_error(projected, q0)
        if error > K2_Q0_REPRODUCTION_TOLERANCE:
            raise ProjectionError("binary marginal-plus-trace control did not recover q0")
    return result


def project_to_q0_marginals(
    raw_joint_log_probs: np.ndarray, q0_joint_log_probs: np.ndarray
) -> ProjectionResult:
    return _project(raw_joint_log_probs, q0_joint_log_probs, trace=False)


def project_to_q0_marginals_and_trace(
    raw_joint_log_probs: np.ndarray, q0_joint_log_probs: np.ndarray
) -> ProjectionResult:
    return _project(raw_joint_log_probs, q0_joint_log_probs, trace=True)


def project_controls(
    raw_joint_log_probs: np.ndarray, q0_joint_log_probs: np.ndarray
) -> ProjectionControls:
    """Compute both controls independently from the same raw forecast."""

    return ProjectionControls(
        marginal_only=project_to_q0_marginals(raw_joint_log_probs, q0_joint_log_probs),
        marginal_and_trace=project_to_q0_marginals_and_trace(
            raw_joint_log_probs, q0_joint_log_probs
        ),
    )


def max_abs_probability_error(left_log_probs: np.ndarray, right_log_probs: np.ndarray) -> float:
    left = canonicalize_joint_log_probs(left_log_probs, name="left_log_probs")
    right = canonicalize_joint_log_probs(right_log_probs, name="right_log_probs")
    if left.shape != right.shape:
        raise ProjectionError("comparison tensors must have the same shape")
    return float(np.max(np.abs(np.exp(left) - np.exp(right))))


__all__ = [
    "FORWARD_KL_DIRECTION",
    "K2_Q0_REPRODUCTION_TOLERANCE",
    "MARGINAL_AND_TRACE_CONTROL",
    "MARGINAL_CONTROL",
    "PROBABILITY_RESIDUAL_TOLERANCE",
    "PROJECTION_INTERNAL_CONVERGENCE_TOLERANCE",
    "PROJECTION_MAXIMUM_CYCLES",
    "PROJECTION_MINIMUM_CYCLES",
    "PROJECTION_POLISH_BLOCK_CYCLES",
    "ProjectionControls",
    "ProjectionDiagnostics",
    "ProjectionError",
    "ProjectionResult",
    "canonicalize_joint_log_probs",
    "fixed_marginal_trace_bounds",
    "max_abs_probability_error",
    "probabilities_to_log_probs",
    "project_controls",
    "project_to_q0_marginals",
    "project_to_q0_marginals_and_trace",
]
