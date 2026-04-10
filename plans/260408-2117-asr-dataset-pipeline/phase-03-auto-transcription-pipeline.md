---
phase: 3
title: "Auto-Transcription Pipeline"
status: Pending
priority: P1
effort: 2d
depends_on: [2]
---

# Phase 3: Auto-Transcription Pipeline

## Context Links
- [Plan Overview](plan.md)
- [Phase 2: Segmentation](phase-02-vad-segmentation-and-diarization.md) (input)
- [Phase 4: Quality Filtering](phase-04-quality-filtering-and-tiering.md) (next)

## Overview

Run faster-whisper with large-v3-turbo across all segments using multi-GPU batch inference. Extract transcripts + confidence metadata for quality filtering. This is the core auto-labeling step.

## Key Insights

- faster-whisper (CTranslate2 backend) is 4x faster than OpenAI Whisper with identical accuracy
- large-v3-turbo: 8x faster than large-v3, WER ~15-18% on Vietnamese — good enough for bootstrapping
- Key confidence signals: `no_speech_prob`, `avg_logprob`, `compression_ratio`
- Vietnamese needs `language="vi"` forced — auto-detect wastes compute and sometimes picks wrong language
- `beam_size=5` is the sweet spot; higher beams give diminishing returns
- Multi-GPU: partition segments across GPUs, each GPU runs its own inference process
- For call center summarization: all turns need high accuracy, especially entity-rich segments (names, numbers, dates) — wrong entities produce wrong summaries.
- Entity-aware transcription: force higher beam_size on segments detected as entity-rich (numbers, proper nouns)

## Requirements

### Functional
- FR1: Transcribe all segments using faster-whisper large-v3-turbo
- FR2: Force Vietnamese language detection (`language="vi"`)
- FR3: Extract per-segment confidence: avg_logprob, no_speech_prob, compression_ratio
- FR4: Extract word-level timestamps for future alignment use
- FR5: Support multi-GPU parallel inference (4 GPUs)
- FR6: Resume interrupted runs (skip already-transcribed segments)
- FR7: Output: JSONL with transcript + all confidence metadata
- FR8: Tag segments with detected entities (NER pass on auto-transcript) for Phase 4 entity-aware filtering

### Non-Functional
- NFR1: Throughput: 1000h of segments in <12 hours on 4 GPUs
- NFR2: GPU utilization >80% during inference
- NFR3: Memory: <12GB VRAM per GPU (turbo model is smaller than large-v3)

## Architecture

### Module Structure

```
src/asr_dataset/
├── transcription/
│   ├── __init__.py
│   ├── whisper-transcriber.py    # faster-whisper wrapper
│   ├── confidence-extractor.py   # Extract and aggregate confidence scores
│   ├── gpu-scheduler.py          # Distribute work across GPUs
│   └── batch-transcriber.py      # Orchestrate batch inference
scripts/
└── run-transcription.py
configs/
└── transcription.yaml
```

### Data Flow

```
segments/*.wav + segments/metadata.jsonl
  → gpu-scheduler.py (partition segments across GPUs)
  → whisper-transcriber.py (per-GPU inference workers)
  → confidence-extractor.py (aggregate word-level scores to segment-level)
  → transcripts/transcripts.jsonl (transcript + confidence metadata)
```

### Output Schema (JSONL)

```json
{
  "segment_id": "call_001_seg_0042",
  "segment_file": "segments/call_001/call_001_seg_0042.wav",
  "source_file": "call_001.wav",
  "speaker_id": "SPEAKER_01",
  "duration": 23.4,
  "transcript": "xin chào, tôi muốn hỏi về gói cước internet",
  "language": "vi",
  "confidence": {
    "avg_logprob": -0.23,
    "no_speech_prob": 0.02,
    "compression_ratio": 1.4,
    "combined_score": 0.87
  },
  "words": [
    {"word": "xin", "start": 0.0, "end": 0.3, "probability": 0.95},
    {"word": "chào", "start": 0.3, "end": 0.7, "probability": 0.92}
  ],
  "detected_entities": [
    {"text": "5 triệu", "type": "MONEY", "start_char": 15, "end_char": 22},
    {"text": "0909123456", "type": "PHONE", "start_char": 30, "end_char": 40}
  ],
  "has_entities": true,
  "speaker_role": "unknown"  // passed through from Phase 2; assign agent/customer manually or by conversation pattern
}
```

### Configuration (configs/transcription.yaml)

```yaml
transcription:
  model: "large-v3-turbo"
  device: "cuda"
  compute_type: "float16"       # or int8 for faster + less VRAM
  language: "vi"
  beam_size: 5
  best_of: 5
  patience: 1.0
  word_timestamps: true
  vad_filter: false             # already segmented by Phase 2
  condition_on_previous_text: false  # default off; enabled per-segment for same-speaker consecutive (see gpu-scheduler logic)

confidence:
  # Combined score formula weights
  logprob_weight: 0.5
  no_speech_weight: 0.3
  compression_weight: 0.2
  # Thresholds for flagging (used in Phase 4)
  logprob_threshold: -0.5       # lower = less confident
  no_speech_threshold: 0.3      # higher = more likely silence
  compression_min: 0.8          # too low = repetitive hallucination
  compression_max: 2.5          # too high = gibberish

gpu:
  devices: [0, 1, 2, 3]
  batch_size_per_gpu: 16        # concurrent segments per GPU process
  max_workers_per_gpu: 1        # 1 model instance per GPU

resume:
  enabled: true
  checkpoint_file: "transcripts/.checkpoint.json"
```

## Related Code Files

### Files to Create
- `src/asr_dataset/transcription/__init__.py`
- `src/asr_dataset/transcription/whisper-transcriber.py`
- `src/asr_dataset/transcription/confidence-extractor.py`
- `src/asr_dataset/transcription/gpu-scheduler.py`
- `src/asr_dataset/transcription/batch-transcriber.py`
- `scripts/run-transcription.py`
- `configs/transcription.yaml`
- `tests/test_transcription/test_whisper_transcriber.py`
- `tests/test_transcription/test_confidence_extractor.py`

## Implementation Steps

### Step 1: Whisper Transcriber (`whisper-transcriber.py`)
1. Initialize `faster_whisper.WhisperModel` with CTranslate2 backend
2. Transcribe single segment, return segments + word timestamps
3. Force `language="vi"`, disable VAD filter (already segmented)
4. Set `condition_on_previous_text=False` (segments are independent)

```python
# Pseudocode
class WhisperTranscriber:
    def __init__(self, model_size: str, device: str, compute_type: str):
        self.model = WhisperModel(model_size, device=device,
                                   compute_type=compute_type)

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        segments, info = self.model.transcribe(
            str(audio_path), language="vi", beam_size=5,
            word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False
        )
        words, text_parts = [], []
        for seg in segments:
            text_parts.append(seg.text)
            if seg.words:
                words.extend(seg.words)
        return TranscriptResult(
            text=" ".join(text_parts).strip(),
            words=words,
            avg_logprob=mean(s.avg_logprob for s in segments),
            no_speech_prob=max(s.no_speech_prob for s in segments),
            compression_ratio=mean(...)
        )
```

### Step 2: Confidence Extractor (`confidence-extractor.py`)
1. Aggregate word-level probabilities to segment-level
2. Compute combined score: weighted sum of normalized logprob, inverse no_speech_prob, compression_ratio penalty
3. Flag anomalies: compression_ratio <0.8 (hallucinated repetition) or >2.5 (gibberish)

**Combined score formula:**
```
combined = (logprob_weight * normalize(avg_logprob)) +
           (no_speech_weight * (1 - no_speech_prob)) +
           (compression_weight * compression_penalty(ratio))

where compression_penalty = 1.0 if 0.8 < ratio < 2.5, else 0.0
```

### Step 3: GPU Scheduler (`gpu-scheduler.py`)
1. Read segment list, **group by source_file + speaker_id**, sort by turn_index within groups
2. Partition **groups** (not individual segments) across GPUs to keep same-speaker consecutive segments together
3. Spawn one `multiprocessing.Process` per GPU with `CUDA_VISIBLE_DEVICES` set
4. Each process loads its own WhisperModel instance
5. For consecutive same-speaker segments: pass `condition_on_previous_text=True` + previous transcript as `initial_prompt` → maintains context for entity names/numbers
6. On speaker change: reset to `condition_on_previous_text=False`
7. Collect results via `multiprocessing.Queue`

### Step 4: Batch Transcriber (`batch-transcriber.py`)
1. Load segment metadata from Phase 2 JSONL
2. Check checkpoint file, skip already-transcribed segments
3. Launch GPU scheduler
4. Write results to output JSONL as they complete (streaming write)
5. Update checkpoint after each batch
6. Generate summary: total transcribed, avg confidence, duration stats

### Step 4b: Entity Detection (post-transcription)
- After transcription, run lightweight NER (regex for Vietnamese phone numbers, money amounts, dates + underthesea NER for names)
- Tag entities in transcript metadata
- This is used by Phase 4 for entity-aware tiering

```python
import re
from underthesea import ner

PHONE_PATTERN = re.compile(r'\b0[0-9]{9}\b')
MONEY_PATTERN = re.compile(r'\b\d+\s*(triệu|nghìn|đồng|k)\b', re.IGNORECASE)

def detect_entities(text: str) -> list[dict]:
    entities = []
    for m in PHONE_PATTERN.finditer(text):
        entities.append({"text": m.group(), "type": "PHONE", "start_char": m.start(), "end_char": m.end()})
    for m in MONEY_PATTERN.finditer(text):
        entities.append({"text": m.group(), "type": "MONEY", "start_char": m.start(), "end_char": m.end()})
    # underthesea for PERSON, DATE, PRODUCT
    for word, tag, chunk, ner_tag in ner(text):
        if ner_tag not in ("O", ""):
            entities.append({"text": word, "type": ner_tag.split("-")[-1]})
    return entities
```

### Step 5: CLI Entry Point
- Args: segments_dir, metadata_jsonl, output_dir, config_path
- Progress bar with ETA based on segment count and throughput

## Todo List

- [ ] Implement whisper-transcriber.py with faster-whisper
- [ ] Implement confidence-extractor.py with combined score
- [ ] Implement gpu-scheduler.py for multi-GPU distribution
- [ ] Implement batch-transcriber.py with resume support
- [ ] Create transcription.yaml config
- [ ] Create run-transcription.py CLI
- [ ] Write unit tests for transcriber and confidence extraction
- [ ] Benchmark throughput on 4 GPUs
- [ ] Verify Vietnamese transcripts on sample segments (manual check)
- [ ] Test resume after interruption

## Success Criteria

- [ ] All segments transcribed with non-empty text
- [ ] Confidence scores present for every segment
- [ ] Combined score distribution: majority >0.5 (sanity check)
- [ ] Word timestamps present and monotonically increasing
- [ ] Multi-GPU utilization >80%
- [ ] Throughput: ≥80h of audio per GPU per hour (turbo model)
- [ ] Resume works: interrupted run continues without re-transcribing

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Whisper hallucinations on silence/noise segments | High | Medium | Phase 2 VAD should filter most; confidence scores catch rest |
| Vietnamese tone errors in transcript | Medium | Medium | Expected at ~15% WER; human correction in Phase 5 |
| GPU OOM with large-v3-turbo | Low | High | turbo model is ~3GB; float16 fits in 8GB; fallback to int8 |
| faster-whisper version incompatibility | Low | Medium | Pin version in pyproject.toml |
| Code-switching (English words) missed | Medium | Low | Whisper handles code-switching well; force vi but model still recognizes common English |

## Security Considerations

- Transcripts contain customer conversation PII — same security as audio files
- Do not log transcript content at INFO level; use DEBUG only

## Next Steps

→ Phase 4: Use confidence metadata to filter and tier segments into Gold/Silver/Bronze
