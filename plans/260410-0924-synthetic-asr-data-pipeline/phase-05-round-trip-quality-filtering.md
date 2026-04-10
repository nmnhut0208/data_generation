# Phase 5: Round-Trip Quality Filtering

## Context Links
- [Plan Overview](plan.md)
- [Phase 2](phase-02-text-corpus-preparation.md) — ground truth text + entity annotations
- [Phase 3](phase-03-voice-cloning-and-tts-generation.md) — TTS metadata (tone_score, speaker_sim)
- [Phase 4](phase-04-audio-post-processing-and-augmentation.md) — augmented audio

## Overview
- **Priority**: P1 (MOST CRITICAL PHASE)
- **Status**: Pending
- **Effort**: 3d
- **Depends on**: Phase 4 (augmented audio)

Automated quality filtering that replaces human correction entirely. Since we generated the text, we KNOW ground truth — filter by whether ASR models can recover it. Multi-model consensus distinguishes TTS failures from valuable hard samples.

**This phase determines dataset quality. Everything before produces raw material; this phase decides what survives.**

## Key Insights
- We have perfect ground truth (we wrote the text) — no human annotation needed
- Multi-model consensus is the key innovation:
  - All models fail → TTS produced unintelligible audio → DISCARD
  - Strong model succeeds, weak fails → legitimately hard sample → HIGH VALUE
  - All succeed → easy sample → baseline training data
- Entity-level round-trip matters more than raw WER for summarization use case
- Pre-filters (PESQ, STOI, speaker sim) catch obvious TTS failures before expensive ASR inference
- Duplicate detection prevents the model from memorizing repeated patterns
- Phase 3 already performs inline basic filtering (tone + single-model round-trip). Phase 5 adds: multi-model consensus (weak model), entity round-trip, numeric precision, dedup, and final tiering. Volume entering Phase 5 is ~30% less than total generated.

## Requirements

### Functional
- Audio quality pre-filter: PESQ >2.0, STOI >0.80
- Speaker consistency filter: cosine sim ≥0.85 (from Phase 3, re-verify)
- Vietnamese tone filter: F0 deviation threshold (from Phase 3)
- Multi-model round-trip: PhoWhisper-large + PhoWhisper-medium (both Vietnamese-optimized)
- Entity-specific round-trip: compare extracted entities vs ground truth
- Tiered classification: Easy / Medium / Hard / Reject
- Duplicate/near-duplicate detection
- Comprehensive filtering statistics

### Non-functional
- Process 300h audio in <24h (2 GPUs for ASR inference)
- False reject rate <5% (don't discard good samples)
- False accept rate <2% (don't keep bad samples)

## Architecture

### Data Flow (6-step pipeline)
```
augmented/{clean,mild,heavy}/*.wav + ground_truth text + entity annotations
  │
  ├─→ Step 1: Audio Quality Gate
  │     PESQ >2.0, STOI >0.80
  │     → reject ~5-10%
  │
  ├─→ Step 2: Speaker Consistency Gate
  │     cosine sim ≥0.85 (re-verify from Phase 3)
  │     → reject ~2-5%
  │
  ├─→ Step 3: Tone Verification Gate
  │     F0 deviation <5Hz mean
  │     → reject ~3-5%
  │
  ├─→ Step 4: Multi-Model Round-Trip
  │     PhoWhisper-large + PhoWhisper-medium → CER/WER vs ground truth
  │     → classify into Easy/Medium/Hard/Reject
  │
  ├─→ Step 5: Entity Round-Trip
  │     Extract entities from ASR output → compare with ground truth entities
  │     Entity match rate must be >90%
  │     → reject entity-garbled samples
  │
  └─→ Step 6: Deduplication
        TF-IDF + audio fingerprint similarity
        → remove near-duplicates (keep best quality variant)

Output: tiered dataset with quality metadata
```

### Tiering Logic (Step 4 detail)
```
For each sample, compute:
  wer_strong = WER(phowhisper_large_output, ground_truth)
  wer_weak   = WER(phowhisper_medium_output, ground_truth)

Classification:
  if wer_strong < 5%  AND wer_weak < 5%    → EASY    (baseline)
  if wer_strong < 10% AND wer_weak >= 5%   → MEDIUM  (moderate value)
  if wer_strong < 20% AND wer_weak >= 15%  → HARD    (high value!)
  if wer_strong >= 20%                      → REJECT  (TTS failure)
```

### File Structure
```
src/
├── filtering/
│   ├── audio-quality-filter.py       # PESQ, STOI computation
│   ├── speaker-consistency-filter.py # Re-verify cosine similarity
│   ├── tone-verification-filter.py   # F0 deviation check
│   ├── round-trip-transcriber.py     # Multi-model ASR inference
│   ├── round-trip-scorer.py          # WER/CER computation + tiering
│   ├── entity-round-trip-filter.py   # Entity extraction + comparison
│   ├── deduplication-filter.py       # Near-duplicate detection
│   └── filtering-pipeline.py         # Orchestrate all 6 steps
scripts/
└── run-quality-filtering.py          # CLI entry point
data/
└── filtered/
    ├── easy/                         # Tier 1 samples
    ├── medium/                       # Tier 2 samples
    ├── hard/                         # Tier 3 samples (most valuable)
    ├── rejected/                     # Failed samples (for analysis)
    ├── tier_metadata.jsonl           # Per-sample quality scores
    └── filtering_report.json         # Aggregate statistics
```

## Implementation Steps

### Step 1: Audio Quality Pre-Filter (0.5d)
1. Create `src/filtering/audio-quality-filter.py`:
   ```python
   from pesq import pesq
   from pystoi import stoi

   class AudioQualityFilter:
       def __init__(self, pesq_threshold: float = 2.0, stoi_threshold: float = 0.80):
           self.pesq_threshold = pesq_threshold
           self.stoi_threshold = stoi_threshold

       def evaluate(
           self, degraded: np.ndarray, reference: np.ndarray, sr: int
       ) -> QualityResult:
           # For synthetic data, "reference" = clean TTS output (pre-augmentation)
           # "degraded" = augmented version
           # PESQ: perceptual evaluation of speech quality (ITU-T P.862)
           pesq_score = pesq(sr, reference, degraded, "wb")  # wideband
           # STOI: short-time objective intelligibility
           stoi_score = stoi(reference, degraded, sr, extended=False)
           passed = pesq_score >= self.pesq_threshold and stoi_score >= self.stoi_threshold
           return QualityResult(pesq=pesq_score, stoi=stoi_score, passed=passed)

       def evaluate_clean_only(self, audio: np.ndarray, sr: int) -> QualityResult:
           # For clean samples (no reference): use PESQ against silence-removed version
           # Or use VoiceMOS / DNSMOS for reference-free quality
           # Fallback: STOI only (reference-free mode not available)
           pass
   ```
2. Note: clean augmentation profile has no reference to compare against — use reference-free DNSMOS or skip PESQ for clean tier

### Step 2: Speaker & Tone Re-Verification (0.25d)
1. Create `src/filtering/speaker-consistency-filter.py`:
   - Reuse ECAPA-TDNN from Phase 1
   - Re-extract embedding from augmented audio (noise may shift embedding)
   - Compare with original reference speaker embedding
   - Threshold: cosine sim ≥0.85 (slightly lower than Phase 3 since augmentation adds noise)

2. Create `src/filtering/tone-verification-filter.py`:
   - Reuse tone verifier from Phase 3
   - Re-verify on augmented audio (noise may mask F0)
   - Relax threshold slightly for heavy augmentation profile: deviation <8Hz (vs 5Hz for clean)

### Step 3: Multi-Model Round-Trip (1d)
1. Create `src/filtering/round-trip-transcriber.py`:
   ```python
   class RoundTripTranscriber:
       def __init__(self, devices: list[str] = ["cuda:0", "cuda:1"]):
           # Load both models on separate GPUs if available
           # PhoWhisper uses HuggingFace transformers pipeline (not faster-whisper CTranslate2)
           from transformers import pipeline
           self.strong = pipeline("automatic-speech-recognition", model="vinai/PhoWhisper-large", device=devices[0])
           self.weak = pipeline("automatic-speech-recognition", model="vinai/PhoWhisper-medium", device=devices[-1])

       def transcribe_sample(self, audio_path: Path) -> RoundTripResult:
           # Run both models on same audio
           # Use initial_prompt for domain-aware transcription
           prompt = "Cuộc gọi tổng đài hỗ trợ khách hàng tiếng Việt"
           strong_text = self.strong(str(audio_path), generate_kwargs={"language": "vi", "prompt_ids": prompt})["text"]
           weak_text = self.weak(str(audio_path), generate_kwargs={"language": "vi", "prompt_ids": prompt})["text"]
           return RoundTripResult(strong_text=strong_text, weak_text=weak_text)

       def batch_transcribe(
           self, audio_paths: list[Path], batch_size: int = 32
       ) -> Generator[RoundTripResult, None, None]:
           # Parallel inference: strong on GPU:0, weak on GPU:1
           # Yield results as they complete
   ```

2. Create `src/filtering/round-trip-scorer.py`:
   ```python
   from jiwer import wer, cer

   class RoundTripScorer:
       def score(
           self, ground_truth: str, strong_text: str, weak_text: str
       ) -> TierAssignment:
           # Normalize both: lowercase, remove punctuation, normalize whitespace
           gt_norm = normalize_vietnamese(ground_truth)
           strong_norm = normalize_vietnamese(strong_text)
           weak_norm = normalize_vietnamese(weak_text)

           wer_strong = wer(gt_norm, strong_norm)
           wer_weak = wer(gt_norm, weak_norm)
           cer_strong = cer(gt_norm, strong_norm)

           # Tier assignment
           if wer_strong < 0.05 and wer_weak < 0.05:
               tier = "easy"
           elif wer_strong < 0.10 and wer_weak >= 0.05:
               tier = "medium"
           elif wer_strong < 0.20 and wer_weak >= 0.15:
               tier = "hard"
           else:
               tier = "reject"

           return TierAssignment(
               tier=tier, wer_strong=wer_strong, wer_weak=wer_weak,
               cer_strong=cer_strong
           )
   ```

3. Vietnamese text normalization:
   ```python
   def normalize_vietnamese(text: str) -> str:
       # NFC unicode normalization
       # Lowercase
       # Remove punctuation except Vietnamese diacritics
       # Normalize whitespace
       # Normalize number formats (both digit and spoken form)
       # Handle common Whisper Vietnamese artifacts
   ```

### Step 4: Entity Round-Trip Filter (0.5d)
1. Create `src/filtering/entity-round-trip-filter.py`:
   ```python
   class EntityRoundTripFilter:
       def __init__(self, match_threshold: float = 0.90):
           self.threshold = match_threshold

       def check_entities(
           self,
           ground_truth_entities: list[Entity],
           asr_text: str,  # from strong model
       ) -> EntityMatchResult:
           # 1. Extract entities from ASR output (same NER as Phase 2)
           asr_entities = extract_entities(asr_text)

           # 2. Match ground truth entities to ASR entities
           #    - Exact match for PHONE, DATE (structured)
           #    - Fuzzy match (Levenshtein <2) for PERSON, ADDRESS
           #    - Numeric tolerance for MONEY (within 5%)
           matches = match_entities(ground_truth_entities, asr_entities)

           # 3. Compute match rate
           match_rate = len(matches) / len(ground_truth_entities) if ground_truth_entities else 1.0

           # 4. Entity-specific scores
           per_type_scores = compute_per_type_scores(matches, ground_truth_entities)

           return EntityMatchResult(
               match_rate=match_rate,
               passed=match_rate >= self.threshold,
               per_type=per_type_scores,
               missed_entities=[e for e in ground_truth_entities if e not in matches]
           )
   ```
2. Add numeric precision check — CRITICAL for summarization:
   ```python
   # Numeric precision: CRITICAL for summarization
   # "5 triệu" vs "50 triệu" = 10x error → summary completely wrong
   def check_numeric_precision(self, gt_entities, asr_entities):
       for gt_ent in gt_entities:
           if gt_ent.type in ("MONEY", "PHONE"):
               matched = find_matching_entity(asr_entities, gt_ent)
               if matched and gt_ent.type == "PHONE":
                   # Phone: must be exact digit match (±0%)
                   if normalize_digits(matched.value) != normalize_digits(gt_ent.value):
                       return False, f"PHONE mismatch: {gt_ent.value} vs {matched.value}"
               elif matched and gt_ent.type == "MONEY":
                   # Money: must be within ±5% of numeric value
                   gt_num = parse_vietnamese_money(gt_ent.value)
                   asr_num = parse_vietnamese_money(matched.value)
                   if abs(gt_num - asr_num) / gt_num > 0.05:
                       return False, f"MONEY mismatch: {gt_ent.value} vs {matched.value}"
       return True, "all_numeric_ok"
   ```
3. Samples failing entity check but passing WER check → investigate (entity may be in different spoken form)
4. Samples failing entity check AND WER check → confirm reject

### Step 5: Deduplication (0.25d)
1. Create `src/filtering/deduplication-filter.py`:
   ```python
   class DeduplicationFilter:
       def find_duplicates(
           self, samples: list[Sample], text_threshold: float = 0.9
       ) -> list[DuplicateGroup]:
           # 1. Text-level dedup:
           #    - TF-IDF vectorization of ground truth text
           #    - Cosine similarity matrix
           #    - Group samples with similarity > threshold
           # 2. Within each group, keep the sample with:
           #    - Best PESQ score (audio quality)
           #    - Best entity match rate
           #    - Prefer "mild" augmentation over "clean" (more training value)
           # 3. Mark duplicates for removal
   ```

### Step 6: Pipeline Orchestrator (0.5d)
1. Create `src/filtering/filtering-pipeline.py`:
   ```python
   class FilteringPipeline:
       def __init__(self, config: FilterConfig):
           self.quality = AudioQualityFilter(config.pesq_th, config.stoi_th)
           self.speaker = SpeakerConsistencyFilter(config.speaker_sim_th)
           self.tone = ToneVerificationFilter(config.tone_dev_th)
           self.transcriber = RoundTripTranscriber(config.devices)
           self.scorer = RoundTripScorer()
           self.entity_filter = EntityRoundTripFilter(config.entity_match_th)
           self.dedup = DeduplicationFilter()

       def filter_all(
           self, augmented_dir: Path, corpus_path: Path, output_dir: Path
       ) -> FilterReport:
           stats = FilterStats()

           for sample in load_samples(augmented_dir, corpus_path):
               # Step 1: Audio quality (cheap, run first)
               quality = self.quality.evaluate(sample.audio, sample.clean_ref, sample.sr)
               if not quality.passed:
                   stats.rejected_quality += 1
                   move_to_rejected(sample, "audio_quality", quality)
                   continue

               # Step 2: Speaker consistency
               speaker = self.speaker.check(sample.audio, sample.ref_embedding)
               if not speaker.passed:
                   stats.rejected_speaker += 1
                   move_to_rejected(sample, "speaker_consistency", speaker)
                   continue

               # Step 3: Tone verification (skip for heavy augmentation)
               if sample.aug_profile != "heavy":
                   tone = self.tone.verify(sample.audio, sample.text, sample.sr)
                   if not tone.passed:
                       stats.rejected_tone += 1
                       move_to_rejected(sample, "tone_verification", tone)
                       continue

               # Step 4: Round-trip transcription (expensive, run after pre-filters)
               rt = self.transcriber.transcribe_sample(sample.audio_path)
               tier = self.scorer.score(sample.ground_truth, rt.strong_text, rt.weak_text)

               if tier.tier == "reject":
                   stats.rejected_roundtrip += 1
                   move_to_rejected(sample, "round_trip", tier)
                   continue

               # Step 5: Entity round-trip
               entity_result = self.entity_filter.check_entities(
                   sample.entities, rt.strong_text
               )
               if not entity_result.passed:
                   stats.rejected_entity += 1
                   move_to_rejected(sample, "entity_mismatch", entity_result)
                   continue

               # Passed all filters — assign to tier
               assign_to_tier(sample, tier, quality, entity_result, output_dir)
               stats.accepted[tier.tier] += 1

           # Step 6: Deduplication within each tier
           for tier_name in ["easy", "medium", "hard"]:
               dupes = self.dedup.find_duplicates(load_tier(output_dir / tier_name))
               remove_duplicates(dupes)
               stats.deduped[tier_name] = len(dupes)

           return generate_report(stats)
   ```

2. Filtering report (`data/filtered/filtering_report.json`):
   ```json
   {
     "total_input": 150000,
     "rejected": {
       "audio_quality": 8000,
       "speaker_consistency": 4000,
       "tone_verification": 5000,
       "round_trip": 12000,
       "entity_mismatch": 3000,
       "deduplication": 6000
     },
     "accepted": {
       "easy": 65000,
       "medium": 30000,
       "hard": 17000
     },
     "acceptance_rate": 0.747,
     "tier_distribution": {"easy": 0.58, "medium": 0.27, "hard": 0.15},
     "entity_scores": {
       "PHONE": 0.94, "MONEY": 0.91, "PERSON": 0.88,
       "DATE": 0.96, "ADDRESS": 0.85
     }
   }
   ```

## Todo List

- [ ] 5.1 Implement audio-quality-filter.py (PESQ + STOI)
- [ ] 5.2 Implement speaker-consistency-filter.py (re-verify on augmented)
- [ ] 5.3 Implement tone-verification-filter.py (relaxed for heavy aug)
- [ ] 5.4 Implement round-trip-transcriber.py (multi-model, multi-GPU)
- [ ] 5.5 Implement round-trip-scorer.py with Vietnamese normalization
- [ ] 5.6 Implement entity-round-trip-filter.py with fuzzy matching
- [ ] 5.7 Implement deduplication-filter.py
- [ ] 5.8 Implement filtering-pipeline.py orchestrator
- [ ] 5.9 Create run-quality-filtering.py CLI
- [ ] 5.10 Run filtering on full augmented corpus
- [ ] 5.11 Analyze filtering report — tune thresholds if reject rate too high
- [ ] 5.12 Spot-check 50 rejected + 50 accepted samples for sanity

## Success Criteria
- Acceptance rate: 60-80% of augmented samples pass all filters
- Tier distribution: Easy 40-60%, Medium 20-35%, Hard 10-20%
- Entity match rate >90% across all accepted samples
- No duplicate pairs with text similarity >0.9 in final dataset
- Rejected samples are genuinely bad (spot-check confirms <5% false rejections)
- Processing: 300h audio filtered in <24h

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Too many rejections (>50%) | Relax thresholds iteratively; investigate which filter rejects most |
| PESQ/STOI fails on clean samples (no reference) | Use DNSMOS for reference-free quality; skip PESQ for clean tier |
| Round-trip WER thresholds too strict for Vietnamese | Calibrate on 100 samples first; Vietnamese WER naturally higher than English |
| Entity matching misses spoken-form numbers | Normalize both digit and spoken form before comparison |
| Multi-model inference too slow | 2 GPUs parallel; batch inference; pre-filter reduces volume by ~15% |

## Security Considerations
- No real audio enters filtering pipeline
- Rejected samples stored separately for analysis but not in training data
- Filter thresholds documented and version-controlled (reproducibility)

## Next Steps
- Phase 6 formats filtered tiers into HuggingFace dataset with curriculum metadata
- Filtering report informs Phase 7 training strategy (tier weights, curriculum schedule)
