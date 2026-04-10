# Phase 4: Audio Post-Processing & Augmentation

## Context Links
- [Plan Overview](plan.md)
- [Phase 1](phase-01-project-setup-and-real-audio-analysis.md) — audio profiles (noise/codec targets)
- [Phase 3](phase-03-voice-cloning-and-tts-generation.md) — raw synthetic audio

## Overview
- **Priority**: P1
- **Status**: Pending
- **Effort**: 2d
- **Depends on**: Phase 3 (raw synthetic audio), Phase 1 (audio profiles)

Transform clean TTS output into phone-realistic audio. This phase bridges the biggest domain gap between synthetic and real: acoustic conditions. Without proper augmentation, clean TTS audio will teach the model nothing about real call center noise.

## Key Insights
- Real call center audio has: narrowband codec (8kHz), background noise (15-25dB SNR), echo, compression artifacts
- Phase 1 audio profiles provide exact target distributions — match them, don't guess
- Keep clean + augmented versions: clean for easy curriculum, augmented for hard
- Augmentation chain order matters: RIR → noise → codec → compression (mimics real signal path)
- Over-augmentation hurts more than under-augmentation — stay within measured distributions
- Real calls have back-channeling: customer says "ừ", "dạ", "vâng" while agent is speaking. Pure turn-taking is unrealistic.

## Requirements

### Functional
- Phone codec simulation (G.711, GSM, AMR narrowband → upsample to 16kHz)
- Background noise injection at measured SNR levels (from Phase 1 profiles)
- Room impulse response (RIR) convolution for reverb
- Compression artifacts (MP3/Opus lossy encode-decode cycle)
- Multiple augmentation profiles per audio (clean, mild, heavy)
- Augmentation parameters sampled from real audio profile distributions

### Non-functional
- Processing speed: >100x realtime (augmentation is CPU-bound, parallelizable)
- No quality regression: augmented audio must remain intelligible
- Output: 16kHz, 16-bit PCM WAV (uniform format)

## Architecture

### Data Flow
```
raw_synthetic/audio/*.wav (clean TTS output)
  + audio_profiles/summary.json (real audio characteristics)
  │
  ├─→ [clean pass-through]    ─→ augmented/clean/*.wav      (curriculum: easy)
  ├─→ [mild augmentation]     ─→ augmented/mild/*.wav       (curriculum: medium)
  └─→ [heavy augmentation]    ─→ augmented/heavy/*.wav      (curriculum: hard)

Augmentation chain (per file):
  clean audio
    → [RIR convolution]          (room reverb)
    → [additive noise]           (office/phone noise at target SNR)
    → [codec simulation]         (narrowband + upsample)
    → [lossy compression cycle]  (optional, for heavy only)
    → augmented audio
```

### File Structure
```
src/
├── augmentation/
│   ├── augmentation-pipeline.py     # Main pipeline orchestrator
│   ├── noise-injector.py            # Additive noise at target SNR
│   ├── codec-simulator.py           # Phone codec simulation
│   ├── rir-convolver.py             # Room impulse response
│   ├── compression-artifact.py      # Lossy encode-decode cycle
│   └── augmentation-profiles.py     # Profile definitions (clean/mild/heavy)
scripts/
└── run-augmentation.py              # CLI entry point
data/
├── noise_bank/                      # Noise samples (downloaded or extracted)
│   ├── office_noise/
│   ├── phone_ring/
│   ├── keyboard/
│   └── ambient/
├── rir_bank/                        # Room impulse responses
└── augmented/
    ├── clean/                       # Pass-through (renamed, consistent format)
    ├── mild/                        # Light augmentation
    ├── heavy/                       # Heavy augmentation
    └── metadata.jsonl               # Augmentation params per file
```

## Implementation Steps

### Step 1: Noise & RIR Bank Preparation (0.25d)
1. Noise source priority (most → least realistic):
   - **PRIMARY**: Extract noise from real audio non-speech regions (Phase 1 output: `data/noise_bank/real_extracted/`)
     - Most realistic option — matches actual call center acoustic environment
     - Use as PRIMARY noise source, MUSAN as supplement for diversity
   - **SUPPLEMENT**: MUSAN (music, speech, noise) — free, well-curated
   - **SUPPLEMENT**: DNS Challenge noise set — Microsoft, high quality
   - Priority: real_extracted > MUSAN > DNS Challenge
2. Download RIR samples:
   - OpenSLR RIR dataset (BUT ReverbDB)
   - Simulated small-room RIRs (office-like, RT60 0.2-0.5s)
3. Store in `data/noise_bank/` and `data/rir_bank/`

### Step 2: Augmentation Components (0.75d)

1. Create `src/augmentation/noise-injector.py`:
   ```python
   class NoiseInjector:
       def __init__(self, noise_dir: Path):
           self.noise_files = list(noise_dir.glob("**/*.wav"))

       def inject(
           self, audio: np.ndarray, sr: int, target_snr_db: float
       ) -> np.ndarray:
           # 1. Select random noise sample
           # 2. Match length (loop or trim)
           # 3. Compute current signal power
           # 4. Scale noise to achieve target SNR
           # 5. Mix: augmented = audio + scaled_noise
           # 6. Clip to [-1, 1]
   ```

2. Create `src/augmentation/codec-simulator.py`:
   ```python
   class CodecSimulator:
       def simulate_phone_codec(
           self, audio: np.ndarray, sr: int = 16000, codec: str = "g711"
       ) -> np.ndarray:
           # 1. Downsample to 8kHz (phone narrowband)
           # 2. Apply codec-specific quantization:
           #    - G.711: mu-law 8-bit quantization
           #    - GSM: via pydub/ffmpeg
           #    - AMR-NB: via ffmpeg
           # 3. Upsample back to 16kHz
           # 4. Result: characteristic phone quality
   ```

3. Create `src/augmentation/rir-convolver.py`:
   ```python
   class RIRConvolver:
       def __init__(self, rir_dir: Path):
           self.rir_files = list(rir_dir.glob("*.wav"))

       def convolve(self, audio: np.ndarray, sr: int) -> np.ndarray:
           # 1. Select random RIR (small room, RT60 <0.5s for phone calls)
           # 2. Convolve: output = signal * rir
           # 3. Normalize to match original loudness
   ```

4. Create `src/augmentation/compression-artifact.py`:
   ```python
   class CompressionArtifact:
       def apply(
           self, audio: np.ndarray, sr: int, format: str = "mp3", bitrate: str = "32k"
       ) -> np.ndarray:
           # 1. Encode to lossy format via ffmpeg/pydub (low bitrate)
           # 2. Decode back to WAV
           # 3. Result: compression artifacts similar to VoIP
   ```

### Step 2b: Back-Channel Injector (0.25d)
1. Create `src/augmentation/backchannel-injector.py`:
   - Vietnamese back-channel words: ["ừ", "dạ", "vâng", "à", "ờ", "ừm", "hả"]
   - Pre-generate short TTS clips (0.3-0.8s) for each back-channel word × multiple speakers
   - For agent turns: randomly inject 1-2 customer back-channels at natural pause points
   - Injection probability: 30% of agent turns get back-channeling
   - Mix at -10dB relative to main speaker (background level)
   - This simulates real conversation dynamics without full overlap modeling

### Step 3: Augmentation Profiles (0.25d)
1. Create `src/augmentation/augmentation-profiles.py`:
   ```python
   @dataclass
   class AugProfile:
       name: str
       rir_prob: float          # probability of applying RIR
       noise_snr_range: tuple   # (min_snr, max_snr) in dB, None = no noise
       codec: str | None        # None, "g711", "gsm", "amr"
       compression: str | None  # None, "mp3_32k", "opus_24k"

   PROFILES = {
       "clean": AugProfile(
           name="clean", rir_prob=0.0, noise_snr_range=None,
           codec=None, compression=None, backchannel_prob=0.0
       ),
       "mild": AugProfile(
           name="mild", rir_prob=0.3, noise_snr_range=(20, 30),
           codec="g711", compression=None, backchannel_prob=0.2
       ),
       "heavy": AugProfile(
           name="heavy", rir_prob=0.7, noise_snr_range=(12, 20),
           codec="gsm", compression="mp3_32k", backchannel_prob=0.4
       ),
   }
   ```
2. Parameter distributions derived from Phase 1 `audio_profiles/summary.json`:
   - Match SNR distribution of real audio (measured in Phase 1)
   - Match codec type distribution (if detectable)
   - If no Phase 1 data yet, use conservative defaults above

### Step 4: Pipeline Orchestrator (0.5d)
1. Create `src/augmentation/augmentation-pipeline.py`:
   ```python
   class AugmentationPipeline:
       def __init__(self, config: AugConfig):
           self.noise = NoiseInjector(config.noise_dir)
           self.codec = CodecSimulator()
           self.rir = RIRConvolver(config.rir_dir)
           self.compression = CompressionArtifact()

       def augment_file(
           self, audio_path: Path, profile: AugProfile, output_dir: Path
       ) -> AugResult:
           audio, sr = load_audio(audio_path)
           # Apply chain in order (mimics real signal path):
           if random.random() < profile.rir_prob:
               audio = self.rir.convolve(audio, sr)
           if profile.noise_snr_range:
               snr = random.uniform(*profile.noise_snr_range)
               audio = self.noise.inject(audio, sr, snr)
           if profile.codec:
               audio = self.codec.simulate_phone_codec(audio, sr, profile.codec)
           if profile.compression:
               audio = self.compression.apply(audio, sr, *profile.compression.split("_"))
           save_audio(output_dir / audio_path.name, audio, sr)
           return AugResult(path=..., profile=profile.name, params={...})

       def augment_all(
           self, input_dir: Path, output_base: Path, profiles: list[str]
       ):
           # Parallel processing with multiprocessing.Pool
           # For each file × each profile → output
           # Progress bar + resume capability
   ```

### Step 5: CLI & Validation (0.25d)
1. Create `scripts/run-augmentation.py`:
   ```
   python scripts/run-augmentation.py \
     --input data/raw_synthetic/audio \
     --output data/augmented \
     --profiles clean,mild,heavy \
     --noise-dir data/noise_bank \
     --rir-dir data/rir_bank \
     --workers 8
   ```
2. Validation checks post-augmentation:
   - All output files exist and are non-zero
   - Duration matches input (within 0.1s tolerance for RIR tail)
   - No clipping (peak <0.99)
   - SNR of augmented files within expected range

## Todo List

- [ ] 4.1 Verify real_extracted noise from Phase 1; supplement with MUSAN/DNS Challenge
- [ ] 4.2 Download/prepare RIR bank (OpenSLR)
- [ ] 4.2b Implement backchannel-injector.py with Vietnamese back-channel TTS clips
- [ ] 4.3 Implement noise-injector.py
- [ ] 4.4 Implement codec-simulator.py (G.711, GSM via ffmpeg)
- [ ] 4.5 Implement rir-convolver.py
- [ ] 4.6 Implement compression-artifact.py
- [ ] 4.7 Define augmentation profiles from Phase 1 audio analysis
- [ ] 4.8 Implement augmentation-pipeline.py with parallel processing
- [ ] 4.9 Create run-augmentation.py CLI
- [ ] 4.10 Run augmentation on full synthetic corpus
- [ ] 4.11 Validate output: duration match, no clipping, SNR in range

## Success Criteria
- 3x dataset size (clean + mild + heavy for each input)
- Augmented audio SNR distribution matches real audio profile (KL divergence <0.1)
- No audio clipping in output files
- Processing speed >100x realtime (CPU parallelized)
- All output files 16kHz, 16-bit PCM WAV

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Augmentation destroys Vietnamese tones | Conservative SNR range (>12dB); verify tone readability post-augmentation |
| ffmpeg not available for codec sim | Docker with ffmpeg pre-installed; fallback to scipy-based mu-law |
| Noise bank not diverse enough | Combine MUSAN + extracted real noise (Phase 1 non-speech regions) |
| Over-augmentation makes samples unintelligible | STOI check >0.65 on augmented samples; reject below threshold |

## Security Considerations
- Noise bank from public datasets only (MUSAN has clear license)
- No real audio copied into augmented output directories

## Next Steps
- Phase 5 runs round-trip quality filtering on augmented audio
- Augmentation profile ("clean"/"mild"/"heavy") feeds into curriculum tier assignment
