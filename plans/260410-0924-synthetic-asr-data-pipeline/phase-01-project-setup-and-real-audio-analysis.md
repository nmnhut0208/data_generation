# Phase 1: Project Setup & Real Audio Analysis

## Context Links
- [Plan Overview](plan.md)
- [Old plan Phase 1](../260408-2117-asr-dataset-pipeline/phase-01-project-setup-and-audio-preprocessing.md) — reuse scaffolding ideas

## Overview
- **Priority**: P1 (blocks everything)
- **Status**: Pending
- **Effort**: 2d
- **Depends on**: Nothing

Run inference-only analysis on real call center audio to extract: pseudo-transcripts, speaker voice bank, and audio environment profile. NO training on real data.

## Key Insights
- Real audio provides 3 critical assets: text (via ASR), voices (via embeddings), and acoustic profile (via signal analysis)
- All 3 are used to make synthetic data realistic — none involve training on real audio
- PhoWhisper-large (VinAI) — fine-tuned Whisper on 844h Vietnamese diverse accents, WER 4.67% on VIVOS — 3x better than vanilla Whisper for Vietnamese, since these bootstrap the entire pipeline
- Vietnamese has 3 major dialect groups (Bắc/Trung/Nam) with significantly different pronunciation. Phase 1 must cluster speakers by dialect for balanced TTS cloning.

## Requirements

### Functional
- Python 3.11+ project with uv/pip, reproducible environment
- PhoWhisper-large inference on all real audio → pseudo-transcripts with timestamps
- ECAPA-TDNN speaker embedding extraction per segment → voice bank
- Audio profile analysis: SNR distribution, sample rate, codec detection, noise fingerprint, F0 range
- Structured output: JSON manifest linking audio_id → transcript + embeddings + profile

### Non-functional
- Process 100h audio in <6h on single GPU (PhoWhisper-large ~20x realtime, same size as Whisper large)
- Embeddings extraction parallelizable across CPU cores
- All outputs reproducible given same input

## Architecture

### Data Flow
```
real_audio/*.wav
  ├─→ [PhoWhisper-large] ─→ pseudo_transcripts/*.json  (text + word timestamps)
  ├─→ [ECAPA-TDNN]       ─→ voice_bank/*.npy           (192-dim embeddings per speaker)
  └─→ [signal analysis]  ─→ audio_profiles/*.json       (SNR, codec, noise, F0)
```

### Project Structure
```
asr_dataset/
├── src/
│   ├── config/
│   │   └── settings.py              # Pydantic settings, paths, model names
│   ├── analysis/
│   │   ├── audio-profile-analyzer.py # SNR, codec, noise fingerprint, F0
│   │   ├── speaker-embedding-extractor.py  # ECAPA-TDNN wrapper
│   │   └── whisper-transcriber.py    # Whisper inference with word timestamps
│   └── utils/
│       ├── audio-io.py               # Load, resample, normalize
│       └── manifest-writer.py        # JSON manifest generation
├── scripts/
│   └── run-real-audio-analysis.py    # CLI entry point for Phase 1
├── data/
│   ├── real_audio/                   # Input (read-only)
│   ├── pseudo_transcripts/           # Output
│   ├── voice_bank/                   # Output
│   └── audio_profiles/              # Output
├── pyproject.toml
└── README.md
```

## Related Code Files
- **Create**: All files in project structure above
- **Modify**: None (greenfield)
- **Delete**: None

## Implementation Steps

### Step 1: Project Scaffolding (0.5d)
1. Init `pyproject.toml` with dependencies:
   ```
   transformers, torch, torchaudio, speechbrain,
   numpy, scipy, pydantic, pydantic-settings, librosa, soundfile,
   pandas, tqdm, typer
   ```
   Note: PhoWhisper requires `transformers` (HuggingFace) — not faster-whisper/CTranslate2
2. Create `src/config/settings.py`:
   ```python
   from pydantic_settings import BaseSettings
   from pathlib import Path

   class Settings(BaseSettings):
       real_audio_dir: Path = Path("data/real_audio")
       pseudo_transcripts_dir: Path = Path("data/pseudo_transcripts")
       voice_bank_dir: Path = Path("data/voice_bank")
       audio_profiles_dir: Path = Path("data/audio_profiles")
       whisper_model: str = "vinai/PhoWhisper-large"
       whisper_device: str = "cuda"
       whisper_batch_size: int = 16
       ecapa_model: str = "speechbrain/spkrec-ecapa-voxceleb"
       target_sample_rate: int = 16000

       class Config:
           env_prefix = "ASR_"
   ```
3. Create `src/utils/audio-io.py` — load/resample/normalize utilities

### Step 2: PhoWhisper Pseudo-Transcription (0.5d)
1. Create `src/analysis/whisper-transcriber.py`:
   - Use HuggingFace `transformers` pipeline (PhoWhisper uses transformers, not faster-whisper CTranslate2)
   - Config: `language="vi"`, `beam_size=5`, `word_timestamps=True`
   - Output per file: `{ "audio_id": str, "segments": [{"start": float, "end": float, "text": str, "words": [...]}] }`
   - Handle long files: Whisper's internal 30s chunking is sufficient
   - Log warnings for segments with low `no_speech_prob` (>0.6)
2. Batch processing with progress bar, resume capability (skip existing outputs)

### Step 3: Speaker Embedding Extraction (0.5d)
1. Create `src/analysis/speaker-embedding-extractor.py`:
   - Load ECAPA-TDNN from SpeechBrain
   - Extract 192-dim embedding per audio segment (use VAD to find speech regions)
   - Cluster embeddings per conversation to identify distinct speakers
   - After speaker clustering, classify dialect:
     ```
     # - F0 patterns differ: Bắc has 6 distinct tones, Nam merges hỏi≈ngã
     # - Consonant features: Bắc distinguishes tr/ch, s/x, r/gi/d; Nam merges them
     # - Use embedding clustering + manual spot-check to label dialect
     # - Target distribution for TTS: 40% Bắc, 30% Nam, 20% Trung, 10% other
     ```
   - Save: `{ "audio_id": str, "speakers": [{"speaker_id": str, "dialect": "bac"|"trung"|"nam"|"other", "embedding": np.array, "segments": [...]}] }`
2. Speaker clustering: agglomerative clustering with cosine distance, threshold 0.7
3. Save embeddings as `.npy` files, metadata as JSON

### Step 4: Audio Profile Analysis (0.5d)
1. Create `src/analysis/audio-profile-analyzer.py`:
   ```python
   def analyze_audio(audio_path: Path) -> AudioProfile:
       # SNR estimation via WADA-SNR or signal/noise energy ratio
       # Codec detection: sample rate, bit depth, compression artifacts
       # Noise fingerprint: spectral profile of non-speech regions
       # F0 range: extract pitch contours, compute mean/std/range
       # Reverberation: RT60 estimation from speech segments
       # 5. Extract noise samples from non-speech regions of real audio
       # Use VAD to identify silence/noise-only segments
       # Save as noise clips for Phase 4 augmentation (more realistic than generic MUSAN)
       # Output: data/noise_bank/real_extracted/*.wav
   ```
2. Aggregate statistics across all files → `data/audio_profiles/summary.json`
   - Distribution plots saved as JSON (for later augmentation parameter tuning)
3. Data flow output:
   ```
   real_audio/*.wav
     ├─→ [PhoWhisper-large] ─→ pseudo_transcripts/*.json
     ├─→ [ECAPA-TDNN]       ─→ voice_bank/*.npy
     ├─→ [signal analysis]  ─→ audio_profiles/*.json
     └─→ [noise extractor]  ─→ noise_bank/real_extracted/  (real noise for augmentation)
   ```

### Step 5: CLI Entry Point & Manifest (0.5d)
1. Create `scripts/run-real-audio-analysis.py` with typer CLI:
   ```
   python scripts/run-real-audio-analysis.py --audio-dir data/real_audio --gpu 0
   ```
2. Orchestrate: transcribe → extract embeddings → analyze profiles
3. Generate master manifest: `data/manifest.json` linking all outputs per audio file

## Todo List

- [ ] 1.1 Create pyproject.toml with all dependencies
- [ ] 1.2 Implement settings.py with Pydantic
- [ ] 1.3 Implement audio-io.py utilities
- [ ] 1.4 Implement whisper-transcriber.py with faster-whisper
- [ ] 1.5 Implement speaker-embedding-extractor.py with ECAPA-TDNN
- [ ] 1.6 Implement audio-profile-analyzer.py (SNR, codec, noise, F0)
- [ ] 1.7 Implement manifest-writer.py
- [ ] 1.8 Create run-real-audio-analysis.py CLI
- [ ] 1.9 Test on 10 sample files end-to-end
- [ ] 1.10 Document output formats in README

## Success Criteria
- All real audio files processed without errors
- Pseudo-transcripts cover >95% of speech regions (by duration)
- Speaker embeddings clustered into distinct speakers per conversation
- Audio profile summary generated with SNR/F0/codec distributions
- Processing rate: >20x realtime for transcription

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Whisper hallucinates on noisy segments | Filter by `no_speech_prob`, log warnings |
| ECAPA fails on short segments (<1s) | Minimum segment duration filter (2s) |
| Real audio in unexpected format | audio-io.py handles ffmpeg conversion |
| GPU OOM with PhoWhisper-large | Use half-precision (fp16), reduce batch size |

## Security Considerations
- Real audio stays in `data/real_audio/` (read-only, never copied to training dirs)
- No real audio paths leak into training manifests
- `.gitignore` excludes `data/` directory entirely

## Next Steps
- Phase 2 uses pseudo-transcripts as seed corpus
- Phase 3 uses voice bank for TTS cloning + audio profiles for augmentation targets
