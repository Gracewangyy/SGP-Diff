# Recasting SAM3 as a Semantic–Structural Prior: Groupwise Preference-Optimized Diffusion for Biomedical Image Segmentation

🚩 Accepted by AAAI2027

Official code repository for **SGP-Diff**.

> **Note:** This repository contains source code and configurations only. Datasets and model weights are not included.

## Abstract

Segmentation foundation models such as SAM3 have demonstrated strong semantic localization capabilities. However, their predictions on biomedical images often exhibit inaccurate boundaries and fragmented structures, particularly for targets with diverse morphologies and topologies. Existing methods primarily rely on mask predictions from segmentation foundation models, overlooking informative semantic and structural cues encoded in their visual representations. Moreover, conventional segmentation objectives do not explicitly prioritize boundary correction in structurally ambiguous regions. To address these limitations, we propose **SGP-Diff**, which recasts SAM3 as a semantic–structural prior for one-step latent diffusion with uncertainty-guided groupwise preference optimization. Specifically, we adapt SAM3 to biomedical images through parameter-efficient fine-tuning to generate initial soft mask proposals. Each proposal is encoded into a compact latent representation and perturbed with Gaussian noise. Conditioned jointly on the biomedical image and the SAM3 proposal, a Diffusion Transformer (DiT) denoises the perturbed latent in a single step to predict the segmentation mask. Meanwhile, we incorporate SAM3 visual representations into intermediate DiT tokens, allowing this semantic–structural prior to guide the denoising process and improve global structural coherence and fine-grained boundary delineation. Finally, stochastic latent perturbations generate diverse candidate masks. An uncertainty-guided groupwise preference objective then ranks these candidates while prioritizing structurally ambiguous regions, favoring those with greater region overlap and higher boundary fidelity. Extensive experiments on the segmentation of mitochondria and vessels demonstrate that SGP-Diff consistently improves segmentation accuracy and structural coherence across diverse biomedical imaging settings.

## Overview

**SGP-Diff** is a one-step latent diffusion framework for biomedical image segmentation that recasts task-adapted **SAM3** as a semantic–structural prior and refines predictions via **Uncertainty-Guided Groupwise Preference Optimization (UGPO)**:

1. **Pretraining**
   - **SAM3 LoRA Adaptation**: Parameter-efficient LoRA fine-tuning of SAM3 on each biomedical target domain to produce soft mask proposals and semantic–structural visual representations.
   - **Mask VAE**: Pretraining a compact latent mask autoencoder (MaskVAEEncoder and MaskDecoder) on ground-truth masks.
2. **Stage 1 — One-Step Latent Diffusion**
   - Encodes the SAM3 soft mask proposal into the mask latent space with a dedicated proposal encoder, perturbs it at timestep $t_a = 250$, and denoises in a single step at $t_d = 100$ using a Diffusion Transformer (SGPDiffCorrectionDiT).
   - Jointly conditions on clean image features and injects SAM3 visual features into intermediate DiT tokens at the 6th block.
   - Trained with Dice + cross-entropy segmentation losses and effective-noise ($\epsilon$) regression.
3. **Stage 2 — Uncertainty-Guided Groupwise Preference Optimization**
   - Generates stochastic candidate masks from the frozen Stage 1 reference model via latent perturbations.
   - Ranks candidates using a composite reward combining whole-mask Dice, uncertainty-guided regional Dice, and regional boundary F1 over structurally ambiguous regions.
   - Optimizes the policy DiT with a groupwise $\epsilon$-preference objective plus zero-noise reference KL regularization.

## Repository Structure

```text
SGP-Diff/
├── run.py                    # Unified CLI entry point for all stages and datasets
├── config.py                 # Hierarchical YAML config loader and path resolver
├── verify.py                 # Optional checkpoint & schema verification utility
├── mask_vae_model.py         # Shared Mask VAE encoder and decoder
├── segmentation.py           # Sliding-window data pipeline, SAM3 condition cache, evaluation
├── segmentation_metrics.py   # Dice, Jaccard, ASD, boundary, and topology metrics
├── requirements.txt          # Python dependencies
├── configs/
│   ├── common.yaml           # Shared defaults across all datasets
│   ├── drive.yaml            # DRIVE overrides
│   ├── fives.yaml            # FIVES overrides
│   ├── h.yaml                # MitoEM-Human (H) overrides
│   ├── r.yaml                # MitoEM-Rat (R) overrides
│   └── requirements.txt      # Recorded dependency snapshot
├── pretrain/
│   ├── common.py             # Shared pretraining path/logging utilities
│   ├── data.py               # Mask-only sliding-window dataset for Mask VAE
│   ├── prepare_lora_coco.py  # COCO annotation builder for SAM3 LoRA training
│   ├── sam3_lora.py          # SAM3 LoRA fine-tuning
│   └── mask_vae.py           # Mask VAE pretraining and reconstruction evaluation
├── stage1/
│   ├── objectives.py         # Supervised segmentation + effective-noise losses
│   └── train.py              # Stage 1 one-step latent diffusion training & evaluation
├── stage2/
│   ├── reward.py             # Uncertainty-guided region & boundary reward
│   ├── pairing.py            # Candidate group selection
│   ├── objective.py          # Groupwise epsilon preference loss & reference KL
│   └── train.py              # Stage 2 UGPO training, evaluation, and self-test
├── dit/
│   ├── models.py             # DiT backbone blocks and embeddings
│   ├── correction.py         # SGPDiffCorrectionDiT (clean image + SAM3 feature injection)
│   ├── scheduler.py          # One-step latent diffusion scheduler
│   └── checkpoint.py         # Checkpoint save/load helpers
└── sam3/                     # SAM3 backbone, LoRA layers, and conditioning helpers
```

## Installation

Requires **Python >= 3.11** and a CUDA-capable GPU. Install a CUDA-compatible build of PyTorch first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data & Weights Setup

All paths in `configs/*.yaml` are resolved relative to the repository root. Place datasets under `data/` and checkpoints under `weights/` (both directories are ignored by Git):

```text
SGP-Diff/
├── data/
│   ├── DRIVE/
│   │   ├── train/{img,lab}/
│   │   └── test/{img,lab}/
│   ├── FIVES/
│   │   ├── train/{Original,"Ground truth"}/
│   │   └── test/{Original,"Ground truth"}/
│   ├── MitoEM-Human/
│   │   ├── train/{img,lab}/
│   │   └── test/{img,lab}/
│   └── MitoEM-Rat/
│       ├── train/{img,lab}/
│       └── test/{img,lab}/
├── weights/
│   └── shared/sam3/base_sam3.pt   # Original pretrained SAM3 checkpoint
└── runs/                          # Auto-created for training outputs & caches
```

> Obtain the pretrained SAM3 base weights from the official [SAM3 release](https://github.com/facebookresearch/sam3) and place the checkpoint at `weights/shared/sam3/base_sam3.pt`.

## Benchmarks & Default Configurations

| Dataset | Config | Train/Test | Size | Window/Stride | Prompt |
|---|---|---:|:---:|:---:|---|
| DRIVE | [`drive.yaml`](configs/drive.yaml) | 20/20 | 584×565 | 512/256 | `Retinal vessel` |
| FIVES | [`fives.yaml`](configs/fives.yaml) | 600/200 | 2048×2048 | 1024/512 | `Retinal vessel` |
| MitoEM-Human (`H`) | [`h.yaml`](configs/h.yaml) | 400/100 | 4096×4096 | 1024/512 | `mitochondria` |
| MitoEM-Rat (`R`) | [`r.yaml`](configs/r.yaml) | 400/100 | 4096×4096 | 1024/512 | `mitochondria` |

## Usage

`<DATASET>` can be `DRIVE`, `FIVES`, `H`, or `R`.

### 1. Training Pipeline

Run each stage sequentially for the target dataset. Outputs and condition caches are written under `runs/`:

```bash
# (Optional for H / R) Prepare COCO annotations for SAM3 LoRA
python run.py <DATASET> prepare-coco

# Pretrain SAM3 LoRA adapter and Mask VAE
python run.py <DATASET> sam3_lora
python run.py <DATASET> mask_vae

# Stage 1: One-step latent diffusion with SAM3 prior injection
python run.py <DATASET> stage1

# Stage 2: Uncertainty-guided groupwise preference optimization (UGPO)
python run.py <DATASET> stage2
```

To point Stage 1 or Stage 2 to newly trained checkpoints from `runs/`, override the checkpoint paths in a custom config file inside `configs/` and pass `--config configs/<your_config>.yaml`.

### 2. Evaluation

```bash
# Evaluate a Stage 1 or Stage 2 checkpoint on the full test split
python run.py <DATASET> <stage1|stage2> --evaluate --checkpoint <CHECKPOINT_PATH>

# Evaluate on a subset of test cases
python run.py <DATASET> <stage1|stage2> --evaluate --cases <N> --checkpoint <CHECKPOINT_PATH>
```

### 3. Pre-generating SAM3 Condition Caches

```bash
python run.py <DATASET> stage1 --prepare --split <train|test>
```

## Acknowledgements

This codebase builds upon [SAM3](https://github.com/facebookresearch/sam3) and [DiT](https://github.com/facebookresearch/DiT). We thank the authors for releasing their implementations.
