---
phase: 1
title: "Project Setup & Audio Preprocessing"
status: Pending
priority: P1
effort: 2d
depends_on: []
---

# Phase 1: Project Setup & Audio Preprocessing

## Context Links
- [Plan Overview](plan.md)
- [Phase 2: VAD & Segmentation](phase-02-vad-segmentation-and-diarization.md) (next)

## Overview

Bootstrap the Python project and build batch audio preprocessing: detect formats, resample to 16kHz mono WAV, apply noise reduction. This is the foundation — every downstream phase consumes its output.

## Key Insights

- Call center audio arrives in mixed formats (MP3, WAV, M4A, OGG) at varying sample rates (8kHz-48kHz)
- Phone audio has narrow bandwidth + line noise; noise reduction helps auto-labeling accuracy but may harm training robustness
- **Dual-output strategy**: keep BOTH original (noisy) + denoised versions. Use denoised for auto-labeling (Phase 3), use original for training (model learns to handle noise)
- 16kHz mono WAV is the universal input format for Whisper, SileroVAD, and pyannote
- Multiprocessing gives near-linear speedup for I/O-bound resampling

## Requirements

### Functional
- FR1: Accept any common audio format (WAV, MP3, M4A, OGG, FLAC)
- FR2: Resample all audio to 16kHz mono WAV (PCM 16-bit)
- FR3: Apply noise reduction tuned for phone/VoIP artifacts
- FR4: Batch process entire directory with multiprocessing
- FR5: Skip already-processed files (idempotent re-runs)
- FR6: Generate preprocessing report (total files, duration, errors)

### Non-Functional
- NFR1: Process 1000h of audio in <4 hours on multi-core machine
- NFR2: Graceful error handling — log and skip corrupt files, don't crash batch
- NFR3: Disk usage: dual WAV output ~4x size of compressed source; plan for ~1TB for 1000h (original + denoised)

## Architecture

### Project Structure

```
asr_dataset/
├── pyproject.toml
├── README.md
├── configs/
│   └── preprocessing.yaml       # All configurable params
├── src/
│   └── asr_dataset/
│       ├── __init__.py
│       ├── preprocessing/
│       │   ├── __init__.py
│       │   ├── audio-loader.py          # Format detection, loading
│       │   ├── audio-normalizer.py      # Resample, mono conversion
│       │   ├── noise-reducer.py         # Noise reduction pipeline
│       │   └── batch-processor.py       # Multiprocessing orchestrator
│       └── utils/
│           ├── __init__.py
│           ├── audio-utils.py           # Shared audio helpers
│           └── logging-config.py        # Structured logging setup
├── scripts/
│   └── run-preprocessing.py     # CLI entry point
├── tests/
│   └── test_preprocessing/
│       ├── test_audio_loader.py
│       ├── test_audio_normalizer.py
│       └── test_noise_reducer.py
├── data/
│   ├── raw/                     # Input: raw audio files
│   └── preprocessed/
│       ├── original/            # Output: 16kHz mono WAV (noisy — for training)
│       └── denoised/            # Output: 16kHz mono WAV (clean — for auto-labeling)
└── plans/
```

### Data Flow

```
raw/ (mixed formats)
  → audio-loader.py (detect format, load as numpy array)
  → audio-normalizer.py (resample 16kHz, convert mono)
  → preprocessed/original/   (16kHz mono WAV — for training, keeps natural noise)
  → noise-reducer.py (spectral gating for phone noise)
  → preprocessed/denoised/   (16kHz mono WAV — for auto-labeling in Phase 3)
  → preprocessing-report.json (stats)
```

### Configuration (configs/preprocessing.yaml)

```yaml
preprocessing:
  target_sample_rate: 16000
  target_channels: 1        # mono
  output_format: "wav"
  output_subtype: "PCM_16"

noise_reduction:
  enabled: true
  stationary: true           # phone line noise is mostly stationary
  prop_decrease: 0.75        # aggressiveness (0.0-1.0), 0.75 = moderate
  n_fft: 2048
  hop_length: 512

batch:
  num_workers: 8             # CPU cores for multiprocessing
  skip_existing: true        # idempotent re-runs
  max_duration_hours: null   # optional cap per file
```

## Related Code Files

### Files to Create
- `pyproject.toml` — project metadata, dependencies
- `configs/preprocessing.yaml`
- `src/asr_dataset/__init__.py`
- `src/asr_dataset/preprocessing/__init__.py`
- `src/asr_dataset/preprocessing/audio-loader.py`
- `src/asr_dataset/preprocessing/audio-normalizer.py`
- `src/asr_dataset/preprocessing/noise-reducer.py`
- `src/asr_dataset/preprocessing/batch-processor.py`
- `src/asr_dataset/utils/__init__.py`
- `src/asr_dataset/utils/audio-utils.py`
- `src/asr_dataset/utils/logging-config.py`
- `scripts/run-preprocessing.py`

## Implementation Steps

### Step 1: Project Scaffolding
1. Create `pyproject.toml` with all dependencies:
   ```toml
   [project]
   name = "asr-dataset"
   version = "0.1.0"
   requires-python = ">=3.10"
   dependencies = [
       "librosa>=0.10.0",
       "soundfile>=0.12.0",
       "noisereduce>=3.0.0",
       "numpy>=1.24.0",
       "tqdm>=4.65.0",
       "pyyaml>=6.0",
       "pandas>=2.0.0",
   ]
   ```
2. Create directory structure as shown above
3. Set up `logging-config.py` with structured JSON logging (file + console)

### Step 2: Audio Loader (`audio-loader.py`)
1. Use `soundfile.info()` for format detection (faster than loading)
2. Fall back to `librosa.load()` for formats soundfile can't handle (MP3)
3. Return: numpy array, original sample rate, duration, channel count
4. Handle corrupt files: catch exceptions, log error, return None

```python
# Pseudocode
def load_audio(filepath: Path) -> tuple[np.ndarray, int] | None:
    try:
        info = sf.info(filepath)
        audio, sr = sf.read(filepath, dtype="float32")
        return audio, sr
    except RuntimeError:
        # Fallback for MP3 etc
        audio, sr = librosa.load(filepath, sr=None, mono=False)
        return audio, sr
    except Exception as e:
        logger.error(f"Failed to load {filepath}: {e}")
        return None
```

### Step 3: Audio Normalizer (`audio-normalizer.py`)
1. Convert stereo/multi-channel to mono (average channels)
2. Resample to 16kHz using `librosa.resample()` (kaiser_best for quality)
3. Normalize amplitude to [-1.0, 1.0] range
4. Save as WAV PCM16 via `soundfile.write()`

### Step 4: Noise Reducer (`noise-reducer.py`)
1. Use `noisereduce.reduce_noise()` with stationary=True for phone noise
2. Apply spectral gating with configurable aggressiveness
3. Clip output to [-1.0, 1.0] to prevent clipping artifacts
4. Optional: detect if audio is already clean (high SNR) and skip

### Step 5: Batch Processor (`batch-processor.py`)
1. Scan input directory recursively for audio files
2. Build work queue, skip already-processed files
3. Use `multiprocessing.Pool` with `imap_unordered` for progress tracking
4. Each worker: load → normalize → denoise → save
5. Collect results, generate summary report JSON

### Step 6: CLI Entry Point (`scripts/run-preprocessing.py`)
1. Parse args: input_dir, output_dir, config_path, num_workers
2. Load YAML config
3. Invoke batch processor
4. Print summary stats

## Todo List

- [ ] Create pyproject.toml with all dependencies
- [ ] Create project directory structure
- [ ] Implement logging-config.py
- [ ] Implement audio-loader.py with format detection
- [ ] Implement audio-normalizer.py (resample + mono)
- [ ] Implement noise-reducer.py (spectral gating)
- [ ] Implement batch-processor.py (multiprocessing)
- [ ] Create preprocessing.yaml config
- [ ] Create run-preprocessing.py CLI
- [ ] Write unit tests for loader, normalizer, reducer
- [ ] Test with sample audio files (mixed formats)
- [ ] Verify output: 16kHz mono WAV, PCM16

## Success Criteria

- [ ] All common audio formats load without error
- [ ] Output files are exactly 16kHz, mono, WAV PCM16
- [ ] Noise reduction measurably improves SNR on phone audio samples
- [ ] Batch processing utilizes multiple CPU cores
- [ ] Corrupt/unreadable files logged and skipped (no crash)
- [ ] Re-running skips already-processed files
- [ ] Processing rate: ≥250h of audio per hour on 8-core machine

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Corrupt audio files crash pipeline | Medium | Medium | try/except per file, log and skip |
| Noise reduction removes speech | Low | High | Conservative prop_decrease=0.75, spot-check samples |
| Disk space exhaustion (WAV is large) | Medium | High | Monitor disk usage, optional streaming processing |
| librosa slow on large files | Low | Medium | Use soundfile as primary loader (C-backed, faster) |

## Security Considerations

- Audio data may contain PII (customer phone calls) — store on encrypted volume
- Do not commit audio files to git (.gitignore `data/`)
- Ensure preprocessing scripts don't leak file paths in logs sent externally

## Next Steps

→ Phase 2: Feed preprocessed 16kHz WAV files into VAD segmentation and speaker diarization
