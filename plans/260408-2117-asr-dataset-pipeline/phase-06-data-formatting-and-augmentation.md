---
phase: 6
title: "Data Formatting & Augmentation"
status: Pending
priority: P1
effort: 2d
depends_on: [5]
---

# Phase 6: Data Formatting & Augmentation

## Context Links
- [Plan Overview](plan.md)
- [Phase 5: Human Correction](phase-05-human-correction-and-validation.md) (input)
- [Phase 7: Training](phase-07-training-and-iterative-improvement.md) (next)

## Overview

Convert corrected transcripts + audio into HuggingFace Datasets format for Whisper fine-tuning. Apply conservative data augmentation (preserving Vietnamese tones). Split data with speaker-awareness to prevent data leakage.

## Key Insights

- Whisper fine-tuning expects HuggingFace `Dataset` with columns: `audio`, `sentence` (or `transcription`)
- Speaker-aware split is critical: same speaker must not appear in both train and test sets (leaks acoustic identity)
- Vietnamese tones are pitch-contour based — aggressive pitch shifting or speed change destroys tonal distinctions
- Conservative augmentation ranges: speed 0.9-1.1x, gain ±3dB, pitch ±1 semitone max
- SpecAugment (frequency/time masking) is safe — doesn't modify the actual audio signal
- Augmentation applied on-the-fly during training is preferred over pre-computing (saves disk, more variety)
- For call center summarization: dataset must preserve **conversation structure** — not just isolated segments
- LLM needs full conversation context: who said what, in what order
- Format should include turn-pairs: (agent turn, customer turn) for summarization context
- Conversation-level splitting (not segment-level): entire conversations go to same split

## Requirements

### Functional
- FR1: Convert corrected JSONL + audio to HuggingFace Dataset (Arrow format)
- FR2: Speaker-aware train/validation/test split (80/10/10)
- FR3: Text normalization: consistent diacritics, number-to-word conversion, lowercase
- FR4: Data augmentation pipeline (offline pre-compute + on-the-fly option)
- FR5: Optionally format for Zipformer/Lhotse (future use)
- FR6: Dataset statistics report: duration per split, vocabulary size, speaker distribution

### Non-Functional
- NFR1: Dataset creation: <1 hour for 1000h of segments
- NFR2: Augmented dataset fits on disk (2-3x original if pre-computed)
- NFR3: Dataset loadable via `datasets.load_from_disk()` in <30s

## Architecture

### Module Structure

```
src/asr_dataset/
├── formatting/
│   ├── __init__.py
│   ├── text-normalizer.py        # Vietnamese text normalization
│   ├── conversation-aware-splitter.py # Train/val/test split by speaker
│   ├── hf-dataset-builder.py     # Build HuggingFace Dataset
│   ├── augmentation-pipeline.py  # Audio augmentation transforms
│   └── dataset-stats.py          # Statistics and validation
scripts/
└── run-formatting.py
configs/
└── formatting.yaml
```

### Data Flow

```
corrected/corrected-transcripts.jsonl + segments/*.wav
  → text-normalizer.py (normalize Vietnamese text)
  → conversation-aware-splitter.py (split by speaker groups)
  → hf-dataset-builder.py (create HuggingFace Dataset)
  → augmentation-pipeline.py (augment training set only)
  → dataset/
      ├── train/          # HuggingFace Dataset (Arrow)
      ├── validation/     # HuggingFace Dataset (Arrow)
      ├── test/           # HuggingFace Dataset (Arrow)
      └── dataset-stats.json
```

### HuggingFace Dataset Schema

```python
features = Features({
    "audio": Audio(sampling_rate=16000),
    "sentence": Value("string"),          # normalized transcript
    "sentence_raw": Value("string"),      # original transcript (before normalization)
    "segment_id": Value("string"),
    "speaker_id": Value("string"),
    "speaker_role": Value("string"),      # "agent", "customer", or "unknown"
    "source_file": Value("string"),
    "duration": Value("float32"),
    "tier": Value("string"),              # gold/silver/bronze
    "was_corrected": Value("bool"),
})

# Conversation-level format (for summarization pipeline)
conversation_features = Features({
    "conversation_id": Value("string"),
    "source_file": Value("string"),
    "turns": Sequence({
        "turn_index": Value("int32"),
        "speaker_role": Value("string"),  # "agent", "customer", or "unknown"
        "audio": Audio(sampling_rate=16000),
        "transcript": Value("string"),
        "entities": Sequence({
            "text": Value("string"),
            "type": Value("string"),
            "start_char": Value("int32"),
            "end_char": Value("int32"),
        }),
    }),
    "full_transcript": Value("string"),  # concatenated for LLM input
    "total_duration": Value("float32"),
    "num_turns": Value("int32"),
})
```

### Configuration (configs/formatting.yaml)

```yaml
splitting:
  train_ratio: 0.80
  validation_ratio: 0.10
  test_ratio: 0.10
  seed: 42
  strategy: "conversation_aware"  # entire conversations go to same split; check no caller appears across splits
  min_speakers_per_split: 5    # ensure speaker diversity in each split

text_normalization:
  lowercase: true
  normalize_unicode: "NFC"     # canonical composition for Vietnamese
  remove_punctuation: false    # keep for Whisper (it generates punctuation)
  number_to_words: false        # keep digits as-is for ASR→LLM pipeline (LLM expects "123" not "một trăm hai mươi ba")
  strip_extra_whitespace: true

augmentation:
  enabled: true
  mode: "precompute"           # "precompute" or "on_the_fly"
  apply_to: "train_only"      # never augment val/test
  num_augmented_copies: 2      # 2x augmented + 1x original = 3x training data
  transforms:
    speed_perturbation:
      enabled: true
      min_rate: 0.9
      max_rate: 1.1            # conservative for Vietnamese tones
    gain:
      enabled: true
      min_gain_db: -3.0
      max_gain_db: 3.0
    noise_injection:
      enabled: true
      min_snr_db: 15.0         # subtle noise only
      max_snr_db: 30.0
      noise_source: "gaussian"  # or path to noise corpus
    spec_augment:
      enabled: true
      freq_mask_param: 27      # max freq mask width
      time_mask_param: 40      # max time mask width
      num_freq_masks: 2
      num_time_masks: 2
    pitch_shift:
      enabled: true
      min_semitones: -1.0      # very conservative for Vietnamese
      max_semitones: 1.0

conversation_format:
  enabled: true
  include_turn_pairs: true
  full_transcript_template: "[{speaker_id}]: {transcript}"
  entity_markup: true  # include entity annotations in output

# Optional: Zipformer/Lhotse format
lhotse:
  enabled: false
  output_dir: "dataset/lhotse"
```

## Related Code Files

### Files to Create
- `src/asr_dataset/formatting/__init__.py`
- `src/asr_dataset/formatting/text-normalizer.py`
- `src/asr_dataset/formatting/conversation-aware-splitter.py`
- `src/asr_dataset/formatting/hf-dataset-builder.py`
- `src/asr_dataset/formatting/augmentation-pipeline.py`
- `src/asr_dataset/formatting/dataset-stats.py`
- `scripts/run-formatting.py`
- `configs/formatting.yaml`
- `tests/test_formatting/test_text_normalizer.py`
- `tests/test_formatting/test_conversation_aware_splitter.py`

## Implementation Steps

### Step 1: Text Normalizer (`text-normalizer.py`)
1. Unicode NFC normalization (critical for Vietnamese diacritics consistency)
2. Lowercase conversion
3. ~~Number-to-words~~ — DISABLED: keep digits as-is for ASR→LLM pipeline. LLM summarizer expects "5 triệu" not "năm triệu"
4. Strip extra whitespace, normalize punctuation spacing
5. Keep filler words (ừ, à, ờ) — they're valid speech

```python
# Pseudocode
def normalize_vietnamese(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    # Numbers kept as-is (digits) for ASR→LLM pipeline
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

### Step 2: Conversation-Aware Splitter (`conversation-aware-splitter.py`)
1. Group segments by **conversation_id** (source_file) — each call is 1 unit
2. Sort conversations by total duration (descending)
3. Greedily assign conversations to splits to match target ratios
4. **Post-split validation**: check no caller (customer speaker) appears in multiple splits
   - If overlap detected: move conflicting conversation to the split where that caller already exists
5. Ensure each split has minimum conversation diversity

```python
# Pseudocode
def split_by_conversation(records: list, ratios: tuple = (0.8, 0.1, 0.1)) -> dict:
    conversations = group_by_source_file(records)
    convs_sorted = sorted(conversations, key=lambda c: c.total_duration, reverse=True)
    train, val, test = [], [], []
    train_dur, val_dur, test_dur = 0, 0, 0
    target_total = sum(c.total_duration for c in convs_sorted)
    # Track which speakers are in which split
    speaker_split_map = {}

    for conv in convs_sorted:
        # Check if any speaker already assigned to a split
        assigned_split = None
        for spk in conv.speaker_ids:
            if spk in speaker_split_map:
                assigned_split = speaker_split_map[spk]
                break

        if assigned_split:
            # Must go to same split as existing speaker
            assigned_split.extend(conv.segments)
        else:
            # Assign to split furthest below its target
            if train_dur / target_total < ratios[0]:
                train.extend(conv.segments)
                train_dur += conv.total_duration
                for spk in conv.speaker_ids:
                    speaker_split_map[spk] = train
            elif val_dur / target_total < ratios[1]:
                val.extend(conv.segments)
                val_dur += conv.total_duration
                for spk in conv.speaker_ids:
                    speaker_split_map[spk] = val
            else:
                test.extend(conv.segments)
                test_dur += conv.total_duration
                for spk in conv.speaker_ids:
                    speaker_split_map[spk] = test
    return {"train": train, "validation": val, "test": test}
```

### Step 3: HuggingFace Dataset Builder (`hf-dataset-builder.py`)
1. Load corrected JSONL
2. Apply text normalization
3. Apply speaker-aware split
4. Create `Dataset` objects with audio column (lazy loading)
5. Save as Arrow format via `dataset.save_to_disk()`

### Step 4: Augmentation Pipeline (`augmentation-pipeline.py`)
1. Use `audiomentations` for waveform transforms (speed, gain, noise, pitch)
2. Use `torchaudio` for SpecAugment (frequency/time masking)
3. Compose transforms with configurable probabilities
4. Pre-compute mode: generate N augmented copies, save as additional rows
5. On-the-fly mode: return a callable transform for training dataloader

```python
# Pseudocode — audiomentations compose
augment = Compose([
    TimeStretch(min_rate=0.9, max_rate=1.1, p=0.5),
    Gain(min_gain_db=-3, max_gain_db=3, p=0.5),
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.3),
    PitchShift(min_semitones=-1, max_semitones=1, p=0.3),
])
```

**Vietnamese tone safety:** pitch shift ±1 semitone is within natural speaker variation; ±2+ risks changing tone category (e.g., sắc→huyền).

### Step 5: Dataset Statistics (`dataset-stats.py`)
1. Per-split: total duration, num segments, num speakers, avg/min/max segment duration
2. Vocabulary: unique words, character set, OOV rate vs Vietnamese dictionary
3. Speaker distribution: segments per speaker histogram
4. Augmentation: ratio of augmented vs original samples

## Todo List

- [ ] Implement text-normalizer.py with Vietnamese number conversion
- [ ] Implement conversation-aware-splitter.py
- [ ] Implement hf-dataset-builder.py
- [ ] Implement augmentation-pipeline.py with conservative ranges
- [ ] Implement dataset-stats.py
- [ ] Create formatting.yaml config
- [ ] Create run-formatting.py CLI
- [ ] Write tests for text normalizer (Vietnamese edge cases)
- [ ] Write tests for speaker-aware splitter (no leakage)
- [ ] Verify dataset loads correctly with `datasets.load_from_disk()`
- [ ] Verify augmented audio preserves Vietnamese tones (manual listen)

## Success Criteria

- [ ] No speaker appears in multiple splits (verified programmatically)
- [ ] Split ratios within ±2% of target (80/10/10)
- [ ] Text normalization: all text is NFC, lowercase, numbers converted
- [ ] Augmented samples sound natural (manual check of 20 samples)
- [ ] Pitch-shifted samples preserve correct Vietnamese tone (linguistic check)
- [ ] Dataset loads in <30s via `load_from_disk()`
- [ ] Dataset statistics report generated

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Speaker-aware split creates unbalanced durations | Medium | Medium | Greedy assignment sorted by duration; accept ±5% deviation |
| Vietnamese number conversion errors | Medium | Medium | Build test suite with common patterns; fallback: keep original |
| Pitch augmentation destroys tones | Medium | High | Max ±1 semitone; manual listening verification; disable if degraded |
| Augmentation creates artifacts | Low | Medium | Subtle ranges only; spot-check augmented samples |
| HuggingFace Dataset format changes | Low | Low | Pin datasets version in pyproject.toml |

## Security Considerations

- Dataset files contain transcripts with PII — encrypted storage
- Do not push dataset to HuggingFace Hub (private data)
- `.gitignore` the `dataset/` directory

## Next Steps

→ Phase 7: Fine-tune Whisper-large-v3 using the formatted dataset
