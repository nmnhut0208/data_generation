---
title: "Vietnamese ASR Training Dataset Pipeline"
description: "End-to-end pipeline: raw call center audio → preprocessed → segmented → transcribed → filtered → corrected → augmented → fine-tuned Whisper model"
status: pending
priority: P1
effort: 34d
branch: dev
tags: [asr, whisper, vietnamese, dataset, pipeline]
created: 2026-04-08
---

# Vietnamese ASR Training Dataset Pipeline

## Approach

Build a semi-supervised data pipeline that converts 100-1000h of raw Vietnamese call center audio into a high-quality ASR training dataset. Core loop: auto-label with Whisper-large-v3-turbo → quality-filter into tiers → human-correct low-confidence segments → fine-tune Whisper-large-v3 → re-label → repeat.

**Target**: WER 15% → 10% → 7-8% over 2 semi-supervised rounds.

**Optimized for call center summarization pipeline (ASR → LLM). Prioritizes entity accuracy and conversation structure over raw WER.**

## Phase Overview

| # | Phase | Status | Effort | Depends On |
|---|-------|--------|--------|------------|
| 1 | [Project Setup & Audio Preprocessing](phase-01-project-setup-and-audio-preprocessing.md) | Pending | 2d | — |
| 2 | [VAD, Segmentation & Diarization](phase-02-vad-segmentation-and-diarization.md) | Pending | 3d | Phase 1 |
| 3 | [Auto-Transcription Pipeline](phase-03-auto-transcription-pipeline.md) | Pending | 2d | Phase 2 |
| 4 | [Quality Filtering & Tiering](phase-04-quality-filtering-and-tiering.md) | Pending | 4d | Phase 3 |
| 5 | [Human Correction & Validation](phase-05-human-correction-and-validation.md) | Pending | 14d | Phase 4 |
| 6 | [Data Formatting & Augmentation](phase-06-data-formatting-and-augmentation.md) | Pending | 2d | Phase 5 |
| 7 | [Training & Iterative Improvement](phase-07-training-and-iterative-improvement.md) | Pending | 7d | Phase 6 |

## Dependency Graph

```
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7
                                                                  ↓
                                          Phase 3 ← (re-label with improved model, Round 2)
```

Phase 5 (human correction) is the critical path bottleneck at ~14 days / ~750 annotation hours.

## Timeline (34 days / ~5 weeks)

- **Week 1**: Phases 1-3 (setup, preprocess, segment, transcribe)
- **Week 2**: Phase 4 (filtering + pilot calibration — 4 days)
- **Week 2-4**: Phase 5 (human correction — 14 days, critical path)
- **Week 5**: Phases 6-7 (format, train, iterate)
- **Week 5+**: Semi-supervised Round 2 re-uses Phases 3-7 with improved model

## Key Risks

1. **Human correction bottleneck** — 750h annotation; mitigate with aggressive Gold-tier filtering to reduce correction volume
2. **Vietnamese tone preservation** — augmentation must not distort F0; mitigate with conservative pitch/speed ranges
3. **Speaker diarization accuracy** — pyannote may struggle with overlapping speakers; mitigate with overlap detection + filtering
4. **GPU memory** — Whisper-large-v3 needs 24GB; mitigate with LoRA + gradient checkpointing
5. **Entity accuracy risk** — wrong names/numbers = wrong summaries; mitigate with entity-aware tiering and entity-specific correction priority
6. **Conversation structure** — segments must preserve turn-taking context for LLM summarization; mitigate with conversation-aware segmentation and turn metadata

## Prerequisites (before Phase 1)

| Item | Why | When to prepare |
|------|-----|-----------------|
| **HuggingFace token** + pyannote model agreement | pyannote-audio 3.1 requires accepted license on HF Hub | Before Phase 2 |
| **GPU driver + CUDA** | Diarization (Phase 2), transcription (Phase 3), training (Phase 7) | Before Phase 1 |
| **Disk space ~1TB** | Dual-output preprocessing (original + denoised) for 1000h | Before Phase 1 |
| **fasttext lid.176.bin** | Language ID filtering in Phase 4 (~126MB download) | Before Phase 4 |
| **Annotator recruitment** | Phase 5 needs ~750h annotation hours (5-8 annotators × 2 weeks). **Start recruiting during Phase 1-3** to avoid blocking Phase 5 | Start Week 1 |
| **Label Studio instance** | Self-hosted Docker or pip install for Phase 5 | Before Phase 5 |
| **Private test set** | Define format, ensure separate storage, no overlap with training data | Before Phase 7 |

## Models

| Role | Model | Why |
|------|-------|-----|
| Auto-labeling | Whisper large-v3-turbo | 8x faster, acceptable WER for bootstrapping |
| Fine-tuning target | Whisper large-v3 | Best Vietnamese baseline (~15% WER) |
| VAD | SileroVAD | Lightweight, accurate, no GPU needed |
| Diarization | pyannote-audio 3.1 | Language-agnostic, state-of-the-art |
