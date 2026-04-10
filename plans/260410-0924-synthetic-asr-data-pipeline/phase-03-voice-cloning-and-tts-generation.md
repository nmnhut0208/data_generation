# Phase 3: Voice Cloning & TTS Generation

## Context Links
- [Plan Overview](plan.md)
- [Phase 1](phase-01-project-setup-and-real-audio-analysis.md) — voice bank + audio profiles
- [Phase 2](phase-02-text-corpus-preparation.md) — conversation scripts

## Overview
- **Priority**: P1
- **Status**: Pending
- **Effort**: 4d
- **Depends on**: Phase 1 (voice bank), Phase 2 (text corpus)

Convert text corpus into synthetic speech using voice cloning. Clone diverse speakers from real audio reference, generate audio per utterance with varied prosody. Vietnamese tone accuracy is the critical quality gate.

## Key Insights
- Fish Speech S2 Pro: best benchmarks (WER 0.54% CN, 0.99% EN), 80+ languages including Vietnamese, voice cloning with 10-30s reference, RTF 0.195
- VoxCPM2: 30 languages including Vietnamese, 48kHz studio quality, 3 cloning modes + Voice Design (create voices from text descriptions), RTF 0.13, pip install voxcpm
- VietTTS: Vietnamese-optimized, more reliable tones but less speaker diversity
- Strategy: Fish Speech primary (reference-based cloning), VoxCPM2 secondary (Voice Design for missing accents), VietTTS fallback for tone failures
- VoxCPM2 Voice Design creates voices from text descriptions (e.g., 'Giọng nam miền Nam, 40 tuổi, trầm') — fills gaps where no reference audio exists for specific accents/demographics
- Need 50+ distinct speaker profiles (25 agent-like, 25 customer-like) for diversity
- Generate 2-3 variants per utterance (different speakers, slight prosody variation) to increase dataset size
- Reference audio for cloning: 5-15s clean speech per speaker from real audio (Phase 1)
- **Inline quality filtering**: run round-trip check immediately after each TTS generation — reject/regenerate on-the-fly instead of generating everything then filtering separately. Saves disk I/O and compute.
- **Regional accent diversity is CRITICAL**: if TTS only produces Northern accent, model fails on 60%+ of Southern/Central callers
- Target speaker distribution: 40% Bắc, 30% Nam, 20% Trung, 10% other
- Clone reference speakers from each dialect group separately
- Real call center speech has emotional variation: frustrated customers, empathetic agents, bored agents. Flat TTS prosody reduces realism.

## Requirements

### Functional
- Set up Fish Speech, VoxCPM2, and VietTTS inference pipelines
- Select 50+ reference speaker segments from voice bank (diverse gender, age, accent)
- Generate synthetic audio for every utterance in corpus
- Vietnamese tone verification via F0 contour analysis
- Multiple variants per utterance (speaker diversity)
- Metadata: link each audio to source text, speaker, TTS model, generation params

### Non-functional
- Generation speed: >5x realtime per GPU (target: 50k utterances in <48h on 2 GPUs)
- Audio quality: generate at native resolution (VoxCPM2=48kHz, Fish Speech=44.1kHz), **keep high-res intermediate** for Phase 4 augmentation, downsample to 16kHz only at final output for Whisper
- Tone accuracy: F0 deviation <5Hz from reference Vietnamese tone contours
- Speaker consistency: cosine similarity ≥0.85 between generated and reference embedding

## Architecture

### Data Flow
```
voice_bank/*.npy (Phase 1)
  → [speaker selector] → 50+ reference_speakers/
      ├── agent_speakers/   (25+ formal, clear voices)
      └── customer_speakers/ (25+ varied, casual voices)

corpus/conversations.jsonl (Phase 2)
  → [utterance splitter] → utterances to synthesize

reference_speakers/ + utterances
  → [Fish Speech] ─→ raw_synthetic/*.wav + metadata  (speaker has reference audio)
  → [VoxCPM2 Voice Design] ─→ raw_synthetic/*.wav    (no reference audio / accent gap)
  → [tone verifier] ─→ pass / fail
      └── failed → [VietTTS fallback] → raw_synthetic/*.wav
  → [speaker verifier] → cosine sim check vs reference
```

### File Structure
```
src/
├── tts/
│   ├── speaker-selector.py          # Select diverse reference speakers from voice bank
│   ├── fish-speech-synthesizer.py   # Fish Speech S2 Pro inference wrapper
│   ├── voxcpm-synthesizer.py        # VoxCPM2 Voice Design + cloning wrapper
│   ├── viettts-synthesizer.py       # VietTTS fallback wrapper
│   ├── tone-verifier.py             # F0 contour analysis for Vietnamese tones
│   ├── speaker-consistency-checker.py # Cosine sim between generated & reference
│   └── tts-orchestrator.py          # Coordinate generation pipeline
scripts/
└── run-tts-generation.py            # CLI entry point
data/
├── reference_speakers/
│   ├── agent/                        # Reference audio clips
│   └── customer/                     # Reference audio clips
├── raw_synthetic/                    # Generated audio
│   ├── audio/                        # WAV files
│   └── metadata.jsonl                # Generation metadata
└── tts_failures/                     # Failed generations for analysis
```

## Implementation Steps

### Step 1: Speaker Selection from Voice Bank (0.5d)
1. Create `src/tts/speaker-selector.py`:
   ```python
   def select_reference_speakers(
       voice_bank_dir: Path,
       dialect_distribution: dict = {"bac": 0.40, "nam": 0.30, "trung": 0.20, "other": 0.10},
       n_total: int = 50,
       min_duration: float = 5.0,  # seconds
       max_duration: float = 15.0,
   ) -> dict[str, list[SpeakerProfile]]:
       # 1. Load all speaker embeddings from Phase 1 (with dialect labels)
       # 2. Filter: only speakers with clean segments ≥ min_duration
       # 3. For each dialect group: select proportional speakers
       #    - Bắc: 20 speakers (10 agent, 10 customer)
       #    - Nam: 15 speakers (7 agent, 8 customer)
       #    - Trung: 10 speakers (5 agent, 5 customer)
       #    - Other: 5 speakers (2 agent, 3 customer)
       # 4. Within each dialect group: maximize gender/age diversity
       # 5. For each speaker: extract best 5-15s segment (highest SNR)
       # 6. Save reference audio clips + metadata
   ```
2. Output: `data/reference_speakers/{agent,customer}/spk_XXX.wav` + `speakers.json`

### Step 2: Fish Speech Pipeline (1.5d)
1. Create `src/tts/fish-speech-synthesizer.py`:
   ```python
   class FishSpeechSynthesizer:
       def __init__(self, device: str = "cuda"):
           # Load Fish Speech S2 Pro model
           # Supports 80+ languages, Vietnamese in Global Coverage tier
           # Voice cloning with 10-30s reference audio
           # No phonemes or language-specific preprocessing required

       def synthesize(
           self,
           text: str,
           reference_audio: Path,
           speed: float = 1.0,
       ) -> tuple[np.ndarray, float]:
           # 1. Load reference audio (10-30s clean speech)
           # 2. Run Fish Speech inference with Vietnamese text
           # 3. Return (audio_array, duration)

       def batch_synthesize(
           self,
           utterances: list[Utterance],
           speaker_pool: list[SpeakerProfile],
           variants_per_utterance: int = 2,
       ) -> Generator[SynthResult, None, None]:
           # Emotional prosody profiles:
           EMOTION_PROFILES = {
               "neutral":    {"speed": 1.0,  "energy": 1.0},
               "frustrated": {"speed": 1.15, "energy": 1.3},   # faster, louder
               "empathetic": {"speed": 0.95, "energy": 0.9},   # slower, softer
               "urgent":     {"speed": 1.2,  "energy": 1.2},   # fast, clear
               "tired":      {"speed": 0.9,  "energy": 0.8},   # slow, quiet
           }
           # Assign emotion per conversation based on scenario:
           # complaint → customer=frustrated, agent=empathetic
           # urgent_support → customer=urgent, agent=neutral
           # general_inquiry → both=neutral
           # For each utterance:
           #   - Assign speaker from pool (role-aware: agent → agent speakers)
           #   - Speed variation by role:
           #     Agent: 0.9-1.1 (professional)
           #     Customer: 0.7-1.3 (varied)
           #   - Emotional prosody from EMOTION_PROFILES
           #   - Yield results as they complete
   ```
2. GPU memory management:
   - Fish Speech ~8GB VRAM
   - Batch by conversation to keep context
   - Release GPU memory between large batches

### Step 2b: VoxCPM2 Voice Design Pipeline (0.5d)
1. Create `src/tts/voxcpm-synthesizer.py`:
   ```python
   class VoxCPMSynthesizer:
       def __init__(self, device: str = "cuda"):
           # pip install voxcpm
           # VoxCPM2 (2B params), 30 languages including Vietnamese
           # 48kHz studio quality output, RTF 0.13

       def synthesize_with_clone(
           self, text: str, reference_audio: Path, reference_text: str
       ) -> tuple[np.ndarray, float]:
           # Ultimate Cloning mode: reference audio + transcript
           # Best quality when reference audio available

       def synthesize_with_voice_design(
           self, text: str, voice_description: str
       ) -> tuple[np.ndarray, float]:
           # Voice Design mode: create voice from description
           # Example: "Giọng nam miền Nam Việt Nam, 40 tuổi, giọng trầm ấm, nói chậm rãi"
           # Use for creating diverse speakers without reference audio
           # CRITICAL for filling dialect gaps (Trung, other accents)

   # Voice descriptions for dialect diversity:
   VOICE_DESIGNS = {
       "nam_male_40":    "Vietnamese Southern male, 40 years old, deep warm voice, speaks slowly",
       "nam_female_25":  "Vietnamese Southern female, 25 years old, clear bright voice, speaks naturally",
       "trung_male_35":  "Vietnamese Central male, 35 years old, distinctive Central accent",
       "trung_female_30":"Vietnamese Central female, 30 years old, soft voice with Central intonation",
       "bac_male_50":    "Vietnamese Northern male, 50 years old, formal clear pronunciation",
       "bac_female_22":  "Vietnamese Northern female, 22 years old, energetic young voice",
       # ... more variations for diversity
   }
   ```
2. Use VoxCPM2 when speaker has no reference audio (accent gap in voice bank)
   - VoxCPM2 ~6GB VRAM — load sequentially with Fish Speech, not simultaneously

### Step 3: VietTTS Fallback (0.5d)
1. Create `src/tts/viettts-synthesizer.py`:
   - Same interface as Fish Speech synthesizer
   - Used for utterances that fail tone verification after Fish Speech + VoxCPM2
   - VietTTS has built-in Vietnamese phoneme handling
   - Less speaker diversity but most reliable tones
   ```python
   class VietTTSSynthesizer:
       def synthesize(self, text: str, speaker_id: str = "default") -> tuple[np.ndarray, float]:
           # VietTTS inference
           # Limited speaker options but reliable tone accuracy
   ```

### Step 4: Vietnamese Tone Verification (0.5d)
1. Create `src/tts/tone-verifier.py`:
   ```python
   # Vietnamese has 6 tones, each with distinct F0 contour:
   # ngang (level), huyền (falling), sắc (rising), hỏi (dipping-rising),
   # ngã (rising-broken), nặng (dropping)
   
   class ToneVerifier:
       def __init__(self):
           # Load reference F0 contour templates per tone
           # These come from Phase 1 audio profile analysis
       
       def verify_utterance(
           self, audio: np.ndarray, text: str, sr: int = 16000
       ) -> ToneVerifyResult:
           # 1. Extract syllables from text (Vietnamese is syllabic)
           # 2. Determine expected tone per syllable from diacritics
           # 3. Extract F0 contour from audio (CREPE or pYIN)
           # 4. Align syllables to audio (force alignment or DTW)
           # 5. Compare F0 contour per syllable with expected tone template
           # 6. Score: mean F0 deviation across syllables
           # Return: pass (deviation <5Hz mean) / fail + per-syllable scores
   ```
2. Tone failure triggers VietTTS regeneration for that utterance

### Step 5: Speaker Consistency Check (0.25d)
1. Create `src/tts/speaker-consistency-checker.py`:
   ```python
   def check_speaker_consistency(
       generated_audio: np.ndarray,
       reference_embedding: np.ndarray,
       ecapa_model,
       threshold: float = 0.85,
   ) -> tuple[bool, float]:
       # Extract embedding from generated audio
       # Compute cosine similarity with reference
       # Return (pass, similarity_score)
   ```
2. Failed consistency → try different reference segment from same speaker, or different speaker

### Step 6: TTS Orchestrator (0.75d)
1. Create `src/tts/tts-orchestrator.py`:
   ```python
   class TTSOrchestrator:
       def __init__(self, config: TTSConfig):
           self.fish_speech = FishSpeechSynthesizer(device=config.device)
           self.voxcpm = VoxCPMSynthesizer(device=config.device)
           self.viettts = VietTTSSynthesizer()
           self.tone_verifier = ToneVerifier()
           self.speaker_checker = SpeakerConsistencyChecker()
           from transformers import pipeline as hf_pipeline
           self.phowhisper_large = hf_pipeline(
               "automatic-speech-recognition",
               model="vinai/PhoWhisper-large",
               device=config.device,
           )

       def generate_utterance_with_quality_check(self, text, speaker, entities):
           for attempt in range(3):
               # Strategy:
               # 1. If speaker has reference audio → Fish Speech (best quality)
               # 2. If no reference audio (accent gap) → VoxCPM2 Voice Design
               # 3. If both fail tone check → VietTTS fallback
               if speaker.has_reference_audio:
                   audio = self.fish_speech.synthesize(text, speaker.reference_path)
               else:
                   audio = self.voxcpm.synthesize_with_voice_design(text, speaker.voice_description)
               # Inline quality gate: tone + round-trip
               if not self.tone_verifier.verify(audio, text).passed:
                   audio = self.viettts.synthesize(text)  # final fallback
               # Quick round-trip with strong model only (save weak model for Phase 5)
               asr_text = self.phowhisper_large(audio)["text"]
               wer = compute_wer(text, asr_text)
               if wer < 0.25:  # pass basic quality
                   return audio, {"wer_strong": wer, "attempt": attempt}
           return None, {"status": "failed_all_retries"}

       def generate_conversation(
           self, conversation: Conversation, speakers: dict
       ) -> list[SynthResult]:
           # Assign agent speaker + customer speaker for this conversation
           # For each turn: call generate_utterance_with_quality_check
           #   → returns None if failed all retries → log as failure
           #   → save audio + metadata only on success
           
       def generate_all(
           self, corpus_path: Path, output_dir: Path, n_variants: int = 2
       ):
           # Process all conversations with progress tracking
           # Resume capability: skip existing outputs
           # Multi-GPU: split conversations across GPUs
   ```

Note: Phase 5 handles remaining multi-model consensus filtering + entity check + dedup. Basic quality filtering already done inline during Phase 3.

2. Metadata output per generated file:
   ```json
   {
     "audio_path": "raw_synthetic/audio/conv_001_turn_003_v1.wav",
     "conversation_id": "conv_001",
     "turn_index": 3,
     "variant": 1,
     "text": "Dạ số điện thoại của anh là 098 321 4567",
     "speaker_id": "spk_agent_012",
     "tts_model": "fish-speech",  // or "voxcpm2" | "viettts"
     "speed": 1.05,
     "tone_score": 3.2,
     "speaker_cosine_sim": 0.91,
     "duration_seconds": 3.4
   }
   ```

### Step 7: CLI & Monitoring (0.25d)
1. Create `scripts/run-tts-generation.py`:
   ```
   python scripts/run-tts-generation.py \
     --corpus data/corpus/conversations.jsonl \
     --speakers data/reference_speakers/speakers.json \
     --output data/raw_synthetic \
     --variants 2 \
     --gpu 0,1
   ```
2. Progress: estimated time remaining, success/failure counts, tone pass rate
3. Generate summary report: total hours of audio, speaker distribution, failure rate

## Todo List

- [ ] 3.1 Implement speaker-selector.py — select 50+ diverse speakers from voice bank
- [ ] 3.2 Set up Fish Speech S2 Pro — install, test on sample Vietnamese text
- [ ] 3.3 Implement fish-speech-synthesizer.py with batch generation
- [ ] 3.3b Set up VoxCPM2 — install (pip install voxcpm), test Voice Design with Vietnamese descriptions
- [ ] 3.3c Implement voxcpm-synthesizer.py with Voice Design + cloning modes
- [ ] 3.4 Set up VietTTS — install, test as fallback
- [ ] 3.5 Implement viettts-synthesizer.py
- [ ] 3.6 Implement tone-verifier.py with F0 contour analysis
- [ ] 3.7 Implement speaker-consistency-checker.py
- [ ] 3.8 Implement tts-orchestrator.py with retry logic
- [ ] 3.9 Create run-tts-generation.py CLI with multi-GPU support
- [ ] 3.10 Generate full corpus audio (target: 100+ hours synthetic speech)
- [ ] 3.11 Analyze generation stats: tone pass rate, speaker consistency, failure rate

## Success Criteria
- 100+ hours of synthetic speech generated
- Tone verification pass rate >90% (Fish Speech primary → VoxCPM2 secondary → VietTTS fallback)
- Speaker consistency (cosine sim ≥0.85) on >95% of outputs
- 50+ distinct speakers represented in dataset
- Generation failure rate <5% (utterances that fail all retries)
- Each conversation has consistent agent + customer voice throughout

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Fish Speech Vietnamese tone accuracy untested | VoxCPM2 secondary + VietTTS fallback; tone verification gate |
| VoxCPM2 Voice Design quality uncertain for Vietnamese | Only use for accent gaps where no reference exists; verify with tone checker |
| Fish Speech + VoxCPM2 need separate GPU memory | Sequential loading; Fish Speech ~8GB, VoxCPM2 ~6GB; don't load simultaneously |
| Reference audio too noisy for cloning | Pre-filter: only use segments with SNR >20dB |
| Speaker diversity insufficient after clustering | Lower clustering threshold; use VoxCPM2 Voice Design to fill gaps |
| Generation speed too slow | Multi-GPU; batch processing; lower variants if needed |
| TTS model VRAM conflict with Whisper | Sequential pipeline — don't run TTS and Whisper on same GPU simultaneously |

## Security Considerations
- TTS models downloaded from trusted sources (HuggingFace, official repos)
- Voice cloning references are from real audio — no synthetic reference chains
- Generated audio stored locally, no cloud upload during generation

## Next Steps
- Phase 4 applies noise/codec augmentation to raw_synthetic audio
- Phase 5 uses metadata (tone_score, speaker_cosine_sim) as pre-filters
