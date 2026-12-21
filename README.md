# Agreement Conditioning Changes the Estimand: Native-Pair Risk under Crisis Event Shift

Official code and aggregate evaluation records for our AAAI 2027 paper:

> **Agreement Conditioning Changes the Estimand: Native-Pair Risk under Crisis Event Shift**  
> Xovee Xu, Shuojun Lin, Yinghuan Xu, Yichen Xin, Chuan Zhou, Jia Chen, Bei Hui, and Ting Zhong  
> *AAAI Conference on Artificial Intelligence (AAAI), 2027*

This repository implements complete-population native-pair evaluation for multimodal classification with modality-specific annotations ($Y^t, Y^v$), including exact relation-stratified log-loss accounting, label-blind FP64 minimum-KL projection controls ($Q_M$ and $Q_{M,\tau}$), and cross-disaster / cross-dataset experiments on **CrisisMMD** and **MVSA-Single**.

## Setup

Requires **Python 3.11+**:

```bash
pip install -r requirements.txt
pip install -e .
```

*Note:* `scripts/run_qwen3vl.py` requires `transformers>=4.57.1` for `Qwen3-VL` support; all CLIP scripts, smoke tests, and table/figure generation run with `transformers>=4.45.2`.

## Quick Verification (No Datasets or GPU, ~15 s)

Verify the mathematical invariants on synthetic data and regenerate all quantitative tables and figures from the aggregate records in `results/`:

```bash
python examples/smoke.py
python scripts/reproduce_tables_and_figures.py --output-dir generated
```

## Reproducing Experiments from Public Datasets

Raw social-media text, images, and tweet IDs are not redistributed. Download the official releases from their upstream hosts:
- **CrisisMMD v2.0**: [CrisisNLP Portal](https://crisisnlp.qcri.org/crisismmd), extracted to `/path/to/CrisisMMD_v2.0`.
- **MVSA-Single**: [MVSA Release](https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/) (`MVSA_Single.zip`, SHA-256 verified against `configs/mvsa_single.json`).

### 1. CrisisMMD Preparation & Frozen CLIP ViT-L/14

```bash
python scripts/prepare_crisismmd.py \
  --dataset-root /path/to/CrisisMMD_v2.0 \
  --output-dir prepared

python scripts/extract_clip_features.py \
  --manifest prepared/manifest_informative.tsv \
  --image-root /path/to/CrisisMMD_v2.0 \
  --output-dir features

# Pass --reselect to re-run 6-fold source-event checkpoint selection instead of loading configs/crisismmd.json
python scripts/run_frozen_clip.py all \
  --manifest-dir prepared \
  --feature-dir features \
  --work-dir runs/frozen_clip
```

### 2. Full-Encoder CLIP ViT-L/14 Fine-Tuning

```bash
# Pass --reselect to re-run rotated source-event (lr, epoch) selection
python scripts/run_full_clip.py all \
  --manifest prepared/manifest_humanitarian5.tsv \
  --image-root /path/to/CrisisMMD_v2.0 \
  --work-dir runs/full_clip
```

### 3. Zero-Shot Qwen3-VL-8B-Instruct

```bash
python scripts/run_qwen3vl.py all \
  --manifest prepared/manifest_humanitarian5.tsv \
  --image-root /path/to/CrisisMMD_v2.0 \
  --work-dir runs/qwen3vl
```

### 4. MVSA-Single Sentiment

```bash
python scripts/run_mvsa_single.py all \
  --archive /path/to/MVSA_Single.zip \
  --work-dir runs/mvsa_single
```

## Repository Layout

- `src/crisis_pair/` — Core library: deduplication & event splits, prediction heads (`q0`, `Cross`, `Direct`, `Rank-8`, `GroupDRO`, `AgreementHead`), minimum-KL projections, exact NLL decomposition, full-CLIP fine-tuning, Qwen3-VL evaluation, and MVSA-Single group bootstrap.
- `scripts/` — CLI entry points for data preparation, training/inference, scoring, and table/figure reproduction.
- `configs/` — Dataset specifications, model hyperparameters, and source-selected checkpoints.
- `results/` — Privacy-safe aggregate evaluation JSONs across all four experimental settings.
- `examples/smoke.py` — Fast CPU synthetic sanity test.
- [`appendix/technical_appendix.pdf`](appendix/technical_appendix.pdf) — Standalone technical appendix with formal derivations, full per-event tables, and protocol details.

## Citation

```bibtex
@inproceedings{xu2027agreement,
  title     = {Agreement Conditioning Changes the Estimand: Native-Pair Risk under Crisis Event Shift},
  author    = {Xu, Xovee and Lin, Shuojun and Xu, Yinghuan and Xin, Yichen and Zhou, Chuan and Chen, Jia and Hui, Bei and Zhong, Ting},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE). Benchmark datasets remain subject to their upstream terms of use.
