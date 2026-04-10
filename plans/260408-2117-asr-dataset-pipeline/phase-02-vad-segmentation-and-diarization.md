---
phase: 2
title: "VAD, Segmentation & Diarization"
status: Pending
priority: P1
effort: 3d
depends_on: [1]
---

# Phase 2: VAD, Segmentation & Diarization

## Context Links
- [Plan Overview](plan.md)
- [Phase 1: Preprocessing](phase-01-project-setup-and-audio-preprocessing.md) (input)
- [Phase 3: Auto-Transcription](phase-03-auto-transcription-pipeline.md) (next)

## Overview

Split long call recordings into short (5-30s) speech segments suitable for Whisper transcription. Assign speaker labels to each segment via diarization. This phase converts hours-long files into thousands of labeled segments.

## Key Insights

- Whisper degrades on segments >30s; optimal range is 5-30s
- **Turn-based segmentation first**: prioritize cutting at speaker changes (turn boundaries) — preserves conversation structure for summarization. Only split by duration when single turn >30s.
- SileroVAD is CPU-only, fast (~100x real-time), and accurate for speech/non-speech
- Cut at silence boundaries to avoid mid-word splits
- pyannote-audio 3.1 diarization is language-agnostic (acoustic features only) — works for Vietnamese
- Diarization and VAD can run independently then merge results
- Overlapping speech segments should be flagged (not discarded) for Phase 4 filtering
- Conversation-aware segmentation: preserve turn boundaries (agent says X → customer responds Y) for summarization context
- Speaker roles (agent/customer) cannot be auto-detected acoustically for human-to-human audio; use generic SPEAKER_01/SPEAKER_02 from diarization. Agent typically speaks first and greets with company name — role can be inferred manually or by conversation pattern.

## Requirements

### Functional
- FR1: Detect speech regions in preprocessed audio using SileroVAD
- FR2: Split audio into segments of 5-30s, cutting at silence boundaries
- FR3: Merge short speech regions (<2s) with adjacent segments if within gap threshold
- FR4: Run speaker diarization on original long file, then map speaker labels to segments
- FR5: Output: individual WAV files + metadata JSON per source file
- FR6: Detect and flag overlapping speech regions
- FR7: Output conversation turn structure: ordered list of (speaker_id, text) pairs per call
- FR8: Preserve turn-pair boundaries for summarization context

### Non-Functional
- NFR1: VAD + segmentation: process 1000h in <2 hours (CPU-only)
- NFR2: Diarization: process 1000h in <8 hours (1 GPU)
- NFR3: No segment shorter than 0.5s in output
- NFR4: Segment boundaries must not split mid-word (silence-aligned)

## Architecture

### Module Structure

```
src/asr_dataset/
├── segmentation/
│   ├── __init__.py
│   ├── vad-detector.py          # SileroVAD wrapper
│   ├── segment-splitter.py      # Split audio at silence boundaries
│   ├── speaker-diarizer.py      # pyannote diarization wrapper
│   ├── segment-merger.py        # Merge VAD + diarization results
│   └── batch-segmenter.py       # Orchestrate batch processing
scripts/
└── run-segmentation.py          # CLI entry point
configs/
└── segmentation.yaml
```

### Data Flow

```
preprocessed/*.wav (long, 16kHz mono)
  → vad-detector.py (speech timestamps)
  → segment-splitter.py (cut at silence, 5-30s chunks)
  → speaker-diarizer.py (speaker labels per time range)
  → segment-merger.py (assign speaker to each segment, flag overlaps)
  → segments/ (individual WAV files)
  → segments/metadata.jsonl (per-segment metadata)
```

### Output Metadata Schema (JSONL, one line per segment)

```json
{
  "segment_id": "call_001_seg_0042",
  "source_file": "call_001.wav",
  "segment_file": "segments/call_001/call_001_seg_0042.wav",
  "start_time": 125.3,
  "end_time": 148.7,
  "duration": 23.4,
  "speaker_id": "SPEAKER_01",
  "speaker_role": "unknown",  // role (agent/customer) cannot be auto-detected; assign manually or infer from conversation pattern
  "turn_index": 5,
  "previous_turn_id": "call_001_seg_0041",
  "has_overlap": false,
  "vad_confidence": 0.95,
  "num_speakers_in_segment": 1
}
```

### Configuration (configs/segmentation.yaml)

```yaml
vad:
  model: "silero_vad"
  threshold: 0.5            # speech probability threshold
  min_speech_duration: 0.25 # seconds, ignore shorter
  min_silence_duration: 0.3 # seconds, merge gaps shorter than this
  window_size_samples: 512  # 32ms at 16kHz

segmentation:
  min_segment_duration: 0.5   # seconds
  max_segment_duration: 30.0  # seconds
  target_segment_duration: 15.0  # preferred split point
  silence_padding: 0.1       # seconds of silence to keep at boundaries
  merge_gap_threshold: 0.5   # merge speech regions closer than this

diarization:
  model: "pyannote/speaker-diarization-3.1"
  min_speakers: 2
  max_speakers: 5            # call center: agent + customer + possible transfers
  huggingface_token: "${HF_TOKEN}"  # required for pyannote

batch:
  num_workers_vad: 8         # CPU workers for VAD
  num_workers_diarization: 1 # GPU-bound, 1 worker per GPU
  gpu_devices: [0, 1, 2, 3]
```

## Related Code Files

### Files to Create
- `src/asr_dataset/segmentation/__init__.py`
- `src/asr_dataset/segmentation/vad-detector.py`
- `src/asr_dataset/segmentation/segment-splitter.py`
- `src/asr_dataset/segmentation/speaker-diarizer.py`
- `src/asr_dataset/segmentation/segment-merger.py`
- `src/asr_dataset/segmentation/batch-segmenter.py`
- `scripts/run-segmentation.py`
- `configs/segmentation.yaml`
- `tests/test_segmentation/test_vad_detector.py`
- `tests/test_segmentation/test_segment_splitter.py`

## Implementation Steps

### Step 1: VAD Detection (`vad-detector.py`) — runs on CPU
1. Load SileroVAD model via `torch.hub`
2. Process audio in chunks (512 samples = 32ms at 16kHz)
3. Return list of speech regions: `[(start_sec, end_sec, confidence), ...]`
4. Merge adjacent speech regions separated by <min_silence_duration

```python
# Pseudocode
def detect_speech(audio: np.ndarray, sr: int = 16000) -> list[SpeechRegion]:
    model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad")
    get_speech_ts = utils[0]
    timestamps = get_speech_ts(torch.tensor(audio), model, sampling_rate=sr)
    return [SpeechRegion(ts["start"]/sr, ts["end"]/sr) for ts in timestamps]
```

### Step 2: Speaker Diarization (`speaker-diarizer.py`) — runs on GPU, parallel with Step 1
1. Load pyannote pipeline (requires HuggingFace token + model agreement)
2. Run diarization on the full-length source file (not segments)
3. Return timeline: `[(start, end, speaker_label), ...]`
4. Handle GPU assignment for multi-GPU parallel processing

```python
# Pseudocode
def diarize(audio_path: Path, num_speakers: tuple = (2, 5)) -> list[DiarSegment]:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                         use_auth_token=hf_token)
    pipeline.to(torch.device("cuda"))
    diarization = pipeline(audio_path, min_speakers=num_speakers[0],
                           max_speakers=num_speakers[1])
    return [(turn.start, turn.end, speaker) for turn, _, speaker in diarization.itertracks(yield_label=True)]
```

### Step 3: Turn-Based Segment Splitter (`segment-splitter.py`) — AFTER Steps 1+2 complete
Requires both VAD regions (Step 1) and diarization timeline (Step 2) as input.

**Primary strategy: turn-based splitting**
1. Use diarization timeline to identify speaker change points
2. Each speaker turn = 1 segment (preserves conversation structure)
3. Cross-reference with VAD: trim silence at turn boundaries
4. If turn >max_duration (30s): split at silence boundaries within turn
5. If turn <min_duration (0.5s): merge with adjacent same-speaker turn
6. Add silence_padding at boundaries
7. Extract audio segments using array slicing (fast, no re-encoding)
8. Save each segment as individual WAV

**Fallback for long single-speaker turns (>30s):**
- Scan for local energy minima within the turn
- Prefer splits near target_segment_duration (15s)
- Never split within 0.2s of a detected energy peak (likely mid-phoneme)
- Mark sub-segments with same turn_index + sub_index to preserve conversation order

### Step 4: Merge & Enrich Metadata (`segment-merger.py`)
1. For each segment, combine VAD confidence + diarization speaker label
2. Flag segments where >1 speaker has >20% overlap time → `has_overlap=True`
3. Count `num_speakers_in_segment`
4. Assign turn_index and previous_turn_id for conversation structure

### Step 5: Batch Orchestrator (`batch-segmenter.py`)

**Execution order per file:**
```
Step 1 (VAD, CPU) ──┐
                     ├── Step 3 (Turn-based Split) → Step 4 (Merge Metadata) → Output
Step 2 (Diarize, GPU)┘
```
1. VAD + Diarization run **in parallel** (CPU + GPU, no dependency)
2. After both complete: run turn-based splitting (needs both inputs)
3. Merge metadata and save segments + JSONL
4. Generate summary: total segments, duration distribution, speaker stats

### Step 6: CLI Entry Point
- Args: preprocessed_dir, output_dir, config_path
- Progress bars for VAD, diarization, segmentation stages

## Todo List

- [ ] Implement vad-detector.py with SileroVAD
- [ ] Implement segment-splitter.py with silence-boundary splitting
- [ ] Implement speaker-diarizer.py with pyannote 3.1
- [ ] Implement segment-merger.py (VAD + diarization alignment)
- [ ] Implement batch-segmenter.py (parallel orchestration)
- [ ] Create segmentation.yaml config
- [ ] Create run-segmentation.py CLI
- [ ] Write unit tests for VAD and splitter logic
- [ ] Test with real call recordings (multi-speaker, >5 min)
- [ ] Verify segment durations are within 0.5-30s range
- [ ] Verify speaker labels are consistent within segments
- [ ] Add conversation turn structure to output metadata

## Success Criteria

- [ ] All segments are 0.5-30s duration
- [ ] No mid-word splits (verified by manual spot-check of 50 segments)
- [ ] Speaker labels assigned to >95% of segments
- [ ] Overlapping speech regions correctly flagged
- [ ] Metadata JSONL contains all required fields
- [ ] Processing rate: VAD 100x real-time, diarization 10x real-time per GPU

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| pyannote requires HuggingFace token + model agreement | High | High | Document setup steps, fail early with clear error |
| Diarization confuses speakers in noisy audio | Medium | Medium | Accept imperfect labels; diarization is for splitting, not final labels |
| VAD misses quiet speech (whispers, low energy) | Low | Medium | Lower threshold to 0.4, accept more false positives |
| Segments too short after splitting | Medium | Low | Merge logic handles; min 0.5s enforced |
| GPU OOM on very long files (>2h) | Low | Medium | Process in 30-min chunks, stitch diarization timeline |

## Security Considerations

- pyannote requires HuggingFace auth token — store in `.env`, never commit
- Segment files inherit PII sensitivity from source audio

## Next Steps

→ Phase 3: Feed segments into faster-whisper for auto-transcription with confidence scores
