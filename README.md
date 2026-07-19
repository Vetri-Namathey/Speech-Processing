# Dysarthria Acoustic Fusion

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red) ![Status](https://img.shields.io/badge/Status-Active%20Development-brightgreen)

A multi-modal deep learning framework for dysarthria detection and severity classification combining interpretable acoustic features with fine-tuned neural representations.

**Dual-pathway fusion** integrates:

- **Deep Pathway**: LoRA-adapted wav2vec 2.0 (768-dim embeddings)
- **Acoustic Pathway**: MFCC + Praat features (39-dim + 31 clinical descriptors)

Rather than simple concatenation, this architecture enables bidirectional cross-attention between learned and acoustic representations, keeping the model grounded in clinically interpretable speech characteristics.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare data
# Place UA-Speech archives in data/archives/
# (See dataset section for details)

# 3. Run pipeline
jupyter notebook notebooks/01_data_pipeline.ipynb
jupyter notebook notebooks/02_training.ipynb
```

## Motivation

### The Problem with Frozen Models

The baseline approach (frozen wav2vec 2.0 + SVM) achieves strong performance but has critical limitations:

| Limitation | Impact |
|-----------|--------|
| **Opaque reasoning** | Decisions occur entirely in latent space with no clinical interpretability |
| **No adaptation** | Frozen backbone cannot learn pathological speech characteristics |
| **Missing acoustic grounding** | Ignores physical acoustic markers (formant centralization, jitter, shimmer) |

### Our Approach

**Interpretable fusion with learned adaptation:**

- ✅ Fine-tunable encoder captures speech pathology patterns
- ✅ Explicit acoustic features ground decisions in measurable speech characteristics
- ✅ Cross-attention mechanism lets pathways inform each other
- ✅ Explainability through attention weights + acoustic correlates

## Architecture

Three learnable pathways with configurable fusion strategies:

### Pathways

| Pathway | Input | Model | Output |
| --- | --- | --- | --- |
| **Deep** | 16 kHz waveform | wav2vec 2.0 + LoRA adapters | 768-dim embedding |
| **Acoustic** | MFCC (39-dim) | 1D-CNN | 128-dim embedding |
| **Praat** | 31 handcrafted features | Standardized + projection | 256-dim token |

### Fusion Strategies (Ablation Study)

| Model | Strategy | Composition | Purpose |
| --- | --- | --- | --- |
| **D** | Concatenation | Deep + Acoustic (896-dim) | Baseline (simple stacking) |
| **E** | Attention Fusion | Bidirectional cross-attention | Main contribution |
| **F** | Attention + Praat | Model E + interpretable features | Isolate Praat contribution |

### Why This Design

**Adaptability:** LoRA fine-tuning prevents overfitting on small clinical datasets while enabling pathology-specific learning.

**Interpretability:** Acoustic features are *load-bearing* (not decorative) — attention weights reveal which pathways drive predictions, and decisions can be directly correlated to clinical measures (jitter, shimmer, formant frequencies).

**Clinical grounding:** Bypasses the "black box" problem by routing acoustic descriptors directly into classification, keeping the model aligned with speech pathology domain knowledge.

## Dataset: UA-Speech

**Source:** Dysarthric speech corpus from the University of Illinois at Urbana-Champaign

### Composition

- **Total Speakers:** 28
- **Total Utterances:** 21,420 (M6 channel only)
- **Words per Speaker:** 765 isolated words
- **Recording:** 8-microphone array at 16 kHz
- **Blocks:** 3 (B1, B2, B3)

**Dysarthric (15):** F02–F05, M01, M04, M05, M07–M12, M14, M16

**Healthy Controls (13):** CF02–CF05, CM01, CM04–CM06, CM08–CM10, CM12, CM13

### Severity Levels

| Level | Speaker Count | Speakers |
| --- | --- | --- |
| **Very Low** | 4 | M01, M04, F03, M12 |
| **Low** | 3 | M07, F02, M16 |
| **Mid** | 3 | M05, M11, F04 |
| **High** | 5 | M09, M14, M10, M08, F05 |

### Data Access

⚠️ **Audio is not redistributed** — obtain archives from dataset maintainers and place in `data/archives/`

✅ Corpus documentation (lexicon, MLF alignments, license) included in `data/uaspeech_corpus_docs/`

### Data Verification

Early scans had filename parsing errors (matching speaker IDs before microphone channels). Correction involved:

- ✅ Positional extraction of channel from final filename token
- ✅ Filtering macOS resource forks (`._` prefix)
- ✅ Verification: all 28 speakers present, exactly 765 words each, no incomplete speakers

## Evaluation Protocol

### Detection Task

**Leave-One-Speaker-Out (LOSO)** across all 28 speakers

- **Folds:** 28
- **Cross-validation:** Each fold holds out one speaker for testing
- **Training set:** 27 speakers

### Severity Classification Task

**Balanced Leave-One-Speaker-Per-Class-Out**

- **Base distribution:** 4, 3, 3, 5 speakers per severity level
- **Balanced distribution:** 3, 3, 3, 3 (excludes M12, M08, F05)
- **Folds:** 3⁴ = 81 iterations
- **Training set:** 11 speakers per fold

> ⚠️ **Note:** Speaker exclusion for balance is an assumption. Confirm with team before finalizing results.

## Preprocessing Pipeline

### Audio Processing
1. **Resampling:** 16 kHz mono
2. **Silence Trimming:** Voice activity detection
3. **Fixed-length:** Pad/truncate to 4 seconds
4. **Normalization:** Per-utterance z-score

### MFCC Feature Extraction

- **13 Mel coefficients** + delta (Δ) + delta-delta (ΔΔ) = **39 dimensions per frame**
- Matches baseline representation from base paper
- Computed per 25ms window with 10ms hop

### Unified Dataset

All pathways receive:

- ✅ Same underlying audio
- ✅ Identical train/validation splits
- ✅ Matched speaker groupings
- ✅ Synchronized labels

## Repository Structure

**Design principle:** All logic lives in `src/`; notebooks are the interface. To change behavior, edit modules, never notebooks.

```
speech-processing/
├── README.md                          This file
├── ROADMAP.md                         Development phases & milestones
├── requirements.txt                   Python dependencies
│
├── notebooks/                         Interactive workflows
│   ├── 01_data_pipeline.ipynb        Data verification & dataset construction
│   ├── 02_training.ipynb             Model training driver
│   ├── 03_praat_analysis.ipynb       Acoustic feature analysis
│   └── 04_error_analysis.ipynb       Misclassification diagnosis
│
├── data/
│   ├── archives/                     ← Place UA-Speech .tgz here
│   ├── extracted/                    Extracted .wav per speaker
│   └── uaspeech_corpus_docs/         Lexicon, license, reference docs
│
├── outputs/                          Generated artifacts (git-ignored)
│   ├── checkpoints/                  Trained model weights
│   ├── logs/                         TensorBoard training logs
│   ├── predictions/                  Per-fold predictions
│   ├── metrics/                      Performance metrics (JSON)
│   └── figures/                      EDA & analysis plots
│
└── src/                              Core library
    ├── config.py                     Paths, speakers, hyperparameters
    ├── scanning.py                   Data validation & labeling
    ├── preprocessing.py              Audio → MFCC pipeline
    ├── praat.py                      31 acoustic descriptors
    ├── dataset.py                    UASpeechDataset class
    ├── splits.py                     Cross-validation folds
    ├── visualization.py              Plotting utilities
    │
    ├── models/
    │   ├── deep_pathway.py           wav2vec 2.0 (+ LoRA)
    │   ├── acoustic_pathway.py       MFCC CNN
    │   ├── concat_fusion.py          Model D (baseline)
    │   └── attention_fusion.py       Models E & F
    │
    └── training/
        ├── models.py                 Model factory
        ├── runner.py                 TrainingConfig & main loop
        ├── baseline.py               Frozen wav2vec + SVM
        ├── engine.py                 Epoch training/eval
        ├── metrics.py                Accuracy, F1, AUROC, etc.
        └── checkpoint.py             Save/load weights
```

## Getting Started

### Installation

```bash
# 1. Clone and install dependencies
pip install -r requirements.txt
```

### Data Setup

```bash
# 2. Place UA-Speech archives in data/archives/
#    - UASpeech_normalized_C.tgz
#    - UASpeech_normalized_FM.tgz
#
#    Get archives from dataset: moorecognitive.engineering.illinois.edu
```

### Run Pipeline

```bash
# 3. Data preparation
jupyter notebook notebooks/01_data_pipeline.ipynb

# 4. Model training
jupyter notebook notebooks/02_training.ipynb
```

### Training Configuration

```python
from src.training.runner import TrainingConfig, run_training

# Detection (LOSO, 28 folds)
cfg = TrainingConfig(
    task="detection",
    model="attention_fusion",
    max_epochs=50,
    learning_rate=1e-4
)
summary, pooled = run_training(df_m6, cfg)
```

**Available models:** `acoustic`, `deep_frozen`, `deep_lora`, `concat_fusion`, `attention_fusion`, `attention_fusion_praat`

**Quick sanity check:**

```python
cfg = TrainingConfig(
    task="detection",
    model="acoustic",
    max_folds=1,          # Single fold only
    epochs=1,             # One epoch
    limit_samples=24      # 24 samples total
)
```

### Monitoring Training

```bash
# Real-time metrics in TensorBoard
tensorboard --logdir outputs/logs
```

Each fold generates:

- ✅ Model checkpoint
- ✅ Predictions CSV
- ✅ Metrics JSON
- ✅ Confusion matrix
- ✅ ROC curve
- ✅ Embeddings visualization

## Project Status

| Phase | Component | Status |
| --- | --- | --- |
| **1** | Training infrastructure | ✅ Complete |
| **1** | Model factories & configuration | ✅ Complete |
| **2** | Baseline reproduction (SVM) | ⏳ Pending full-scale run |
| **3** | Ablation study (Models D-F) | ⏳ Pending convergence runs |
| **4** | Praat acoustic analysis | ✅ Code complete |
| **5** | Error analysis & diagnosis | ⏳ Awaiting trained models |
| **6** | Attention fusion + interpretability | ⏳ Full-scale + SHAP analysis |

### Implementation Status

| Component | Implementation | Training |
| --- | --- | --- |
| Data pipeline | ✅ Complete | N/A |
| Deep Pathway (LoRA) | ✅ Trainable | ⏳ Pending |
| Acoustic Pathway (CNN) | ✅ Trainable | ⏳ Pending |
| Fusion mechanisms | ✅ All variants | ⏳ Pending |
| Evaluation metrics | ✅ Complete | N/A |

## References

### Base Research

Javanmardi, F., Tirronen, S., Kodali, M., Kadiri, S. R., & Alku, P. (2023).  
*Wav2vec-based Detection and Severity Level Classification of Dysarthria from Speech.*  
ICASSP 2023.

### Dataset

H. Kim, M. Hasegawa-Johnson, A. Perlman, J. Gunderson, T. Huang, K. Watkin, & S. Frame. (2008).  
*Dysarthric Speech Database for Universal Access Research.*  
Interspeech 2008.

**Data access:** moorecognitive.engineering.illinois.edu

### Key Methods

- **Wav2vec 2.0:** Baevski, A., Zhou, Y., Mohamed, A., & Amodei, D. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.
- **LoRA:** Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.
- **MFCC:** Davis, S., & Mermelstein, P. (1980). Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences.

## License & Attribution

This project builds on the UA-Speech corpus research. Ensure compliance with:

- ✅ Dataset license terms
- ✅ Original base paper publication requirements
- ✅ Dataset creators' attribution guidelines

---

**Last updated:** 2026-07-19

**Questions?** See [ROADMAP.md](ROADMAP.md) for detailed phase breakdowns and implementation notes.
