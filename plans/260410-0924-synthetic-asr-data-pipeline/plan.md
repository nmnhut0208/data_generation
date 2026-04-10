---
title: "Synthetic ASR Training Dataset Pipeline"
description: "Generate synthetic Vietnamese call center audio via TTS/voice cloning, train Whisper to generalize to real audio"
status: pending
priority: P1
effort: 18d
branch: dev
tags: [asr, whisper, vietnamese, synthetic-data, tts, voice-cloning, curriculum-learning]
created: 2026-04-10
---

# Synthetic ASR Training Dataset Pipeline

## Constraint

Real audio = inference/reference ONLY. All training data must be synthetic. Model evaluated on real private test set.

## Core Loop

```
Real Audio (inference only)
  → Whisper inference → pseudo-transcripts
  → Speaker embedding extraction → voice bank
  → Audio profile analysis → noise/codec targets

Pseudo-transcripts + LLM-generated scripts
  → TTS (Fish Speech / VoxCPM2 / VietTTS) → synthetic audio
  → Noise/codec augmentation → phone-realistic audio
  → Round-trip quality filter (multi-model consensus)
  → Curriculum dataset (easy → hard)
  → LoRA fine-tune PhoWhisper-large
  → Evaluate on REAL private test set
```

## Phase Overview

| # | Phase | Status | Effort | Depends On |
|---|-------|--------|--------|------------|
| 1 | [Project Setup & Real Audio Analysis](phase-01-project-setup-and-real-audio-analysis.md) | Pending | 2d | — |
| 2 | [Text Corpus Preparation](phase-02-text-corpus-preparation.md) | Pending | 3d | Phase 1 |
| 3 | [Voice Cloning & TTS Generation](phase-03-voice-cloning-and-tts-generation.md) | Pending | 4d | Phase 1, 2 |
| 4 | [Audio Post-Processing & Augmentation](phase-04-audio-post-processing-and-augmentation.md) | Pending | 2d | Phase 3 |
| 5 | [Round-Trip Quality Filtering](phase-05-round-trip-quality-filtering.md) | Pending | 3d | Phase 4 |
| 6 | [Dataset Formatting & Curriculum Design](phase-06-dataset-formatting-and-curriculum-design.md) | Pending | 2d | Phase 5 |
| 7 | [Training, Evaluation & Domain Adaptation](phase-07-training-evaluation-and-domain-adaptation.md) | Pending | 5d | Phase 6 |

## Dependency Graph

```
Phase 1 ──→ Phase 2 ──┐
     │                 ├──→ Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7
     └─────────────────┘                                                 ↓
                                         Phase 2 ← (improved pseudo-transcripts, Round 2)
```

## Timeline (18 days / ~2.5 weeks)

- **Day 1-2**: Phase 1 (real audio analysis — inference only)
- **Day 2-5**: Phase 2 (text corpus) + Phase 3 setup/pilot (overlap: TTS setup while LLM generates scripts)
- **Day 5-8**: Phase 3 (TTS generation with integrated round-trip filtering)
- **Day 8-9**: Phase 4 (augmentation)
- **Day 9-11**: Phase 5 (remaining quality filtering + dedup)
- **Day 11-12**: Phase 6 (dataset formatting)
- **Day 12-18**: Phase 7 (training + evaluation + adaptation)

## Key Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Synthetic→real domain gap too large (>5% WER) | HIGH | HIGH | Aggressive noise/codec augmentation matching real profile; curriculum learning; domain adaptation loop |
| Vietnamese tone degradation in TTS | MEDIUM | HIGH | F0 contour verification; VietTTS fallback; tone-specific rejection filter |
| TTS speaker diversity insufficient | MEDIUM | MEDIUM | Clone 50+ speakers from real audio; vary prosody/speed per generation |
| Entity garbling in TTS output | MEDIUM | HIGH | Entity-specific round-trip test; regenerate failed entities with slower TTS speed |
| GPU memory for TTS + Whisper | LOW | MEDIUM | Sequential pipeline; Fish Speech ~8GB, VoxCPM2 ~6GB; don't load simultaneously |

## Honest Assessment

Synthetic-only training will likely achieve 3-8% worse WER than real-data training. This gap is acceptable because:
1. We have NO legal/practical option to train on real audio
2. Curriculum learning on hard samples reduces the gap
3. Semi-supervised iteration progressively improves quality
4. For summarization, entity accuracy matters more than raw WER — and entities are verifiable

## Models

| Role | Model | Why |
|------|-------|-----|
| Pseudo-labeling (inference) | **PhoWhisper-large** (VinAI) | Vietnamese-optimized, WER 4.67% VIVOS — 3x better than vanilla Whisper on Vietnamese |
| Fine-tuning target | **PhoWhisper-large** (LoRA) | Already adapted on 844h Vietnamese diverse accents → fine-tune for call center domain |
| Round-trip strong | **PhoWhisper-large** | Best Vietnamese accuracy = strictest quality filter |
| Round-trip weak | **PhoWhisper-medium** | Same family, smaller — Vietnamese-optimized consensus pair |
| TTS (primary) | Fish Speech S2 Pro | Best benchmarks, Vietnamese supported, 80+ langs, voice cloning |
| TTS (secondary) | VoxCPM2 | Voice Design (create voices from descriptions), 48kHz, 30 langs incl. Vietnamese |
| TTS (fallback) | VietTTS | Vietnamese-optimized, reliable tone handling |
| Speaker embeddings | ECAPA-TDNN (speechbrain) | Robust speaker verification for clone quality |
| Diarization (explore) | VibeVoice-ASR (Microsoft, 9B) | ASR+Diarization+Timestamp in one model — pilot test for Vietnamese quality |

## Prerequisites

| Item | Why |
|------|-----|
| Multi-GPU server with CUDA | TTS generation + Whisper training |
| Real call center audio (read access) | Inference: pseudo-transcripts, speaker embeddings, audio profiles |
| Private real test set (held out) | Final evaluation — never used in any pipeline step |
| Real audio validation subset (~2-5h) | Early gap detection during training — used for eval only, never for training |
| LLM API access (GPT/Claude) | Generating additional conversation scripts |
| Disk ~500GB | Synthetic audio + augmented variants |
