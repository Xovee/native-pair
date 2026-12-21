"""Native-pair multimodal risk evaluation under crisis event shift (AAAI 2027).

Core modules:
- ``data`` / ``splits``: CrisisMMD v2.0 loading, cross-event deduplication, and
  leave-one-event-out / source-only split plans.
- ``features`` / ``models`` / ``training``: Frozen CLIP ViT-L/14 feature alignment,
  native-pair prediction heads (``q0``, ``Cross``, ``Direct``, ``Rank-8``,
  ``GroupDRO``, and ``AgreementHead``), and deterministic FP32 fitting.
- ``projection``: Label-blind FP64 minimum-KL information projections matching
  ``q0`` marginals (``Q_M``) and marginals plus agreement mass (``Q_{M,tau}``).
- ``scoring``: Native-pair log-loss decomposition (``L_R^J = M_R + C_R``),
  calibration diagnostics, model-order reversal checks, and exact sign-flip tests.
- ``experiment``: Frozen-CLIP source selection and outer-fold orchestration.
- ``full_clip``: End-to-end CLIP ViT-L/14 fine-tuning and paired event bootstrap.
- ``qwen3vl``: Zero-shot Qwen3-VL-8B-Instruct typed-prefix log-likelihood evaluation.
- ``mvsa``: MVSA-Single GB18030 preparation, pHash<=4 duplicate-group split, and
  paired group bootstrap.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
