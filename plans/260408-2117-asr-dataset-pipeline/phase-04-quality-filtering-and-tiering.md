---
phase: 4
title: "Quality Filtering & Tiering"
status: Pending
priority: P1
effort: 4d
depends_on: [3]
---

# Phase 4: Quality Filtering & Tiering

## Context Links
- [Plan Overview](plan.md)
- [Phase 3: Transcription](phase-03-auto-transcription-pipeline.md) (input)
- [Phase 5: Human Correction](phase-05-human-correction-and-validation.md) (next)

## Overview

Apply a multi-stage quality cascade to classify each transcribed segment into Platinum (high confidence + entities verified), Gold (high confidence, use directly), Silver (medium confidence, prioritize for correction), or Bronze (low confidence, correct or discard). Uses value-based tiering optimized for summarization — entity accuracy drives tier assignment. This determines the human correction workload.

## Key Insights

- **Call center summarization principle**: "Đúng entity > Đúng từng từ". A segment with correct entities but minor filler word errors is MORE valuable than a perfect filler-word segment with no entities.
- All turns (agent + customer) need quality assurance — no auto-Gold tier based on speaker role
- Entity-rich segments: highest priority for quality assurance
- Aggressive Gold-tier filtering reduces human correction volume dramatically — aim for 40-60% Gold
- Multiple orthogonal signals (SNR, confidence, text patterns) catch different failure modes
- Whisper hallucinations have characteristic patterns: repeated phrases, very low compression ratio, high no_speech_prob
- Vietnamese-specific: check for impossible character sequences, missing diacritics clusters
- Speaker overlap segments have unreliable transcripts — demote to Silver/Bronze
- **Cross-model validation**: if 2 models agree on transcript → high-confidence Gold (single-model confidence is biased)
- **Language ID**: Whisper sometimes outputs Japanese/Korean on noise segments — fasttext langdetect catches junk
- **Duplicate detection**: call center scripts repeat heavily ("Xin chào, cảm ơn quý khách...") — deduplicate to reduce annotation load and prevent training bias
- **Semantic coherence**: character-level checks miss grammatically impossible Vietnamese — perplexity scoring catches these
- **Phone audio specifics**: narrowband 300-3400Hz, clipping, echo — SNR alone is insufficient
- **Threshold calibration**: pilot on 1-5% data first, plot score distributions, set thresholds by precision@tier — not arbitrary cutoffs

## Requirements

### Functional
- FR1: Compute SNR for each segment audio
- FR2: Apply duration filter (0.5-30s, discard outliers)
- FR3: Apply confidence threshold cascade (Gold >0.75, Silver 0.5-0.75, Bronze <0.5)
- FR4: Detect Whisper hallucinations via text patterns
- FR5: Demote overlap segments (from Phase 2 metadata)
- FR6: Vietnamese text validation (character set, basic plausibility)
- FR7: Output tiered dataset with statistics report
- FR8: All thresholds configurable via YAML
- FR9: Cross-model validation — run Whisper-medium as second opinion, promote to Gold if transcripts match (CER <5%)
- FR10: Language ID per segment — reject if detected language is not Vietnamese or English (fasttext lid.176.bin)
- FR11: Duplicate/near-duplicate detection — cluster similar transcripts, keep 1 representative per cluster for annotation, track duplicates for balanced training
- FR12: Semantic coherence scoring — Vietnamese LM perplexity check to catch word-salad transcripts
- FR13: Phone audio quality checks — clipping detection, bandwidth analysis, echo detection
- FR14: Pilot calibration mode — run on 1-5% sample, output score distributions + histograms, suggest thresholds by precision target

### Non-Functional
- NFR1: Filter 1M segments in <30 minutes (CPU-only, pandas-based)
- NFR2: Produce clear statistics: tier distribution, rejection reasons, duration per tier

## Architecture

### Module Structure

```
src/asr_dataset/
├── filtering/
│   ├── __init__.py
│   ├── audio-quality-analyzer.py  # SNR + clipping + bandwidth + echo detection
│   ├── text-validator.py          # Vietnamese text quality + language ID + coherence
│   ├── hallucination-detector.py  # Whisper hallucination patterns
│   ├── cross-model-validator.py   # Whisper-medium second opinion, transcript agreement
│   ├── duplicate-detector.py      # Near-duplicate clustering (MinHash/SimHash)
│   ├── quality-scorer.py          # Combine all signals into tier
│   ├── tier-assigner.py           # Assign Gold/Silver/Bronze + stats
│   ├── pilot-calibrator.py        # Run on sample, plot distributions, suggest thresholds
│   └── batch-filter.py            # Orchestrate filtering pipeline
scripts/
├── run-filtering.py
└── run-pilot-calibration.py       # Calibrate thresholds before full run
configs/
└── filtering.yaml
```

### Data Flow

```
transcripts/transcripts.jsonl + segments/*.wav
  → snr-calculator.py (per-segment SNR)
  → text-validator.py (Vietnamese text checks)
  → hallucination-detector.py (pattern matching)
  → quality-scorer.py (weighted combination)
  → tier-assigner.py (Gold/Silver/Bronze classification)
  → filtered/
      ├── platinum.jsonl      (entity-rich + high confidence → entity-only verification)
      ├── gold.jsonl           (high confidence, no entities → use directly)
      ├── silver.jsonl         (medium confidence → prioritize correction)
      ├── bronze.jsonl         (low confidence → correct or discard)
      ├── rejected.jsonl       (noise/hallucination → archive)
      └── filtering-report.json
```

### Filtering Cascade (order matters — cheapest checks first)

```
Stage 1:  Duration filter        → reject if <0.5s or >30s
Stage 2:  Audio quality check    → reject if clipping >5%, bandwidth <200Hz, echo score >0.8
Stage 3:  SNR filter             → reject if SNR <5dB, demote if <10dB
Stage 4:  No-speech filter       → reject if no_speech_prob >0.6
Stage 5:  Language ID            → reject if lang ∉ {vi, en} (fasttext, <1ms/segment)
Stage 6:  Hallucination check    → reject if detected (repeated phrases, compression anomaly)
Stage 7:  Overlap check          → demote if has_overlap=true (from Phase 2 diarization)
Stage 8:  Text validation        → demote if suspicious Vietnamese patterns
Stage 9:  Semantic coherence     → OPTIONAL, disabled by default (false positives on call center slang)
Stage 10: Cross-model validation → run ONLY on medium-confidence (0.4-0.8); promote to Gold if Whisper-medium agrees (CER <5%)
Stage 11: Duplicate detection    → flag clusters, keep 1 representative for annotation
Stage 12: Summarization tiering  → Platinum/Gold/Silver/Bronze by value-based rules (entity + confidence)
```

### Summarization-Aware Tiering Strategy

Instead of pure confidence-based tiering, use VALUE-BASED tiering for summarization:

| Tier | Condition | Action | Why |
|------|-----------|--------|-----|
| **Platinum** | Has entities + high confidence | Verify entities only, skip rest | Entity accuracy = summary accuracy |
| **Platinum** | Has entities + cross-model entity agreement | Use directly | Both models agree on entities |
| **Gold** | No entities + high confidence | Use directly | Low-risk for summary |
| **Silver** | Has entities + medium confidence | MUST correct entities | Wrong entities = wrong summary |
| **Silver** | No entities + medium confidence | Correct if bandwidth | Lower priority |
| **Bronze** | Low confidence + has entities | Correct entities or discard | High risk but high value |
| **Bronze** | Low confidence + no entities | Discard | Low value for summary |
| **Reject** | Noise / hallucination / silence | Discard | No value |

### Calibration-First Workflow (CRITICAL)

Before running full filtering, run `run-pilot-calibration.py` on 1-5% random sample:
1. Compute ALL scores (SNR, confidence, perplexity, cross-model CER) on sample
2. Plot histograms and cumulative distributions for each score
3. Manually label 200 random segments as "good"/"bad"/"unusable"
4. Find optimal thresholds that maximize Gold precision >95% while keeping Gold recall >40%
5. Output recommended thresholds → update `filtering.yaml`
6. Then run full pipeline with calibrated thresholds

### Configuration (configs/filtering.yaml)

```yaml
filtering:
  # Stage 1: Duration
  min_duration: 0.5
  max_duration: 30.0

  # Stage 2: Audio quality
  audio_quality:
    max_clipping_ratio: 0.05       # reject if >5% samples clipped
    min_bandwidth_hz: 200          # reject ultra-narrowband (codec corruption)
    max_echo_score: 0.8            # reject heavy echo (0-1 scale)

  # Stage 3: SNR
  snr_reject_threshold: 5.0       # dB, reject below
  snr_demote_threshold: 10.0      # dB, demote to Silver below

  # Stage 4: No-speech
  no_speech_reject_threshold: 0.6

  # Stage 5: Language ID
  language_id:
    model: "lid.176.bin"           # fasttext language detection
    allowed_languages: ["vi", "en"]
    min_confidence: 0.5            # reject if best lang confidence < threshold

  # Stage 6: Hallucination
  hallucination_patterns:
    max_repeated_phrase_ratio: 0.5
    min_unique_chars: 5
    max_compression_ratio: 2.5
    min_compression_ratio: 0.8

  # Stage 7: Overlap
  demote_overlapping: true

  # Stage 8: Text validation
  vietnamese_char_check: true
  min_word_count: 2
  max_word_count: 500

  # Stage 9: Semantic coherence (OPTIONAL — may false-positive on call center slang)
  coherence:
    enabled: false                 # disabled by default; enable only for Bronze tier re-evaluation
    max_perplexity: 500.0          # calibrate via pilot run if enabled
    model: "vinai/phobert-base"    # Vietnamese LM for perplexity
    # WARNING: call center slang ("dạ", "em thưa", "alo alo") triggers false positives

  # Stage 10: Cross-model validation (ONLY on medium-confidence segments to save compute)
  cross_model:
    enabled: true
    second_model: "medium"         # Whisper-medium as second opinion
    agreement_cer_threshold: 0.05  # CER <5% = models agree → promote to Gold
    compute_type: "int8"           # fast + low memory for second model
    min_confidence_to_check: 0.40  # skip segments below this (will be rejected anyway)
    max_confidence_to_check: 0.80  # skip segments above this (already high confidence)
    # This reduces cross-model compute by ~50% vs running on all segments

  # Stage 11: Duplicate detection
  deduplication:
    enabled: true
    method: "minhash"              # minhash or simhash
    similarity_threshold: 0.85     # >85% similar = near-duplicate
    keep_strategy: "highest_confidence"  # keep best representative per cluster

  # Stage 12: Summarization value-based tiers (replaces pure confidence tiers)
  gold_threshold: 0.75            # PLACEHOLDER — set after pilot calibration
  silver_threshold: 0.50          # PLACEHOLDER — set after pilot calibration

summarization:
  enabled: true
  entity_types: ["PERSON", "PHONE", "MONEY", "DATE", "PRODUCT", "ADDRESS"]
  entity_cross_model_check: true   # verify entities match between models
  prioritize_entity_segments: true # entity segments get higher tier

entity_filtering:
  # Cross-model entity agreement
  entity_agreement_threshold: 0.9  # entity text match >90% = agree
  # Segments with entities get tier boost
  entity_tier_boost: true          # medium conf + entity match → Gold

tiering:
  gold_action: "use_directly"
  silver_action: "prioritize_correction"
  bronze_action: "correct_or_discard"
  rejected_action: "archive"       # archive, not delete — for audit

pilot:
  sample_ratio: 0.03              # 3% of data for calibration
  manual_label_count: 200         # human-label 200 segments for threshold tuning
  target_gold_precision: 0.95     # Gold must be 95%+ correct
  target_gold_recall: 0.40        # at least 40% of data should be Gold
```

## Related Code Files

### Files to Create
- `src/asr_dataset/filtering/__init__.py`
- `src/asr_dataset/filtering/audio-quality-analyzer.py` — SNR + clipping + bandwidth + echo
- `src/asr_dataset/filtering/text-validator.py` — Vietnamese text + language ID + coherence
- `src/asr_dataset/filtering/hallucination-detector.py` — Whisper hallucination patterns
- `src/asr_dataset/filtering/cross-model-validator.py` — Whisper-medium second opinion
- `src/asr_dataset/filtering/duplicate-detector.py` — MinHash near-duplicate clustering
- `src/asr_dataset/filtering/quality-scorer.py` — Combine all signals + cascade
- `src/asr_dataset/filtering/tier-assigner.py` — Gold/Silver/Bronze + stats
- `src/asr_dataset/filtering/pilot-calibrator.py` — Threshold calibration on sample
- `src/asr_dataset/filtering/batch-filter.py` — Orchestrate full pipeline
- `scripts/run-filtering.py`
- `scripts/run-pilot-calibration.py` — Run before full filtering
- `configs/filtering.yaml`
- `tests/test_filtering/test_text_validator.py`
- `tests/test_filtering/test_hallucination_detector.py`
- `tests/test_filtering/test_cross_model_validator.py`
- `tests/test_filtering/test_duplicate_detector.py`

## Implementation Steps

### Step 1: Pilot Calibrator (`pilot-calibrator.py`) — RUN FIRST
1. Random sample 3% of data
2. Compute ALL quality scores on sample (SNR, confidence, perplexity, cross-model CER)
3. Plot histograms + CDFs for each score → save as PNG/HTML
4. Randomly select 200 segments → export for manual labeling (good/bad/unusable)
5. After manual labels: compute precision/recall at each threshold
6. Output recommended thresholds with justification
7. Update `filtering.yaml` with calibrated values

```python
# Pseudocode
def calibrate_thresholds(scores_df, manual_labels):
    for metric in ["combined_score", "snr", "perplexity", "cross_cer"]:
        thresholds = np.linspace(scores_df[metric].min(), scores_df[metric].max(), 100)
        for t in thresholds:
            precision = precision_at_threshold(scores_df, manual_labels, metric, t)
            recall = recall_at_threshold(scores_df, manual_labels, metric, t)
        # Find threshold where precision >= 0.95 and recall is maximized
        best = find_optimal(precision_curve, recall_curve, target_precision=0.95)
        print(f"{metric}: recommended threshold = {best}")
```

### Step 2: Audio Quality Analyzer (`audio-quality-analyzer.py`)
1. **SNR**: noisereduce-based estimation (same as before)
2. **Clipping detection**: count samples at ±max amplitude, ratio >5% → reject
3. **Bandwidth analysis**: compute spectral centroid + rolloff, flag if <200Hz (codec corruption)
4. **Echo detection**: autocorrelation-based, flag if strong peak at 50-500ms delay

```python
# Pseudocode
def analyze_audio_quality(audio: np.ndarray, sr: int) -> AudioQuality:
    snr = estimate_snr(audio, sr)
    clipping_ratio = np.mean(np.abs(audio) > 0.99)
    spectral_bw = librosa.feature.spectral_bandwidth(y=audio, sr=sr).mean()
    echo_score = detect_echo(audio, sr)  # autocorrelation peak analysis
    return AudioQuality(snr=snr, clipping_ratio=clipping_ratio,
                        bandwidth=spectral_bw, echo_score=echo_score)
```

### Step 3: Language ID + Text Validator (`text-validator.py`)
1. **Language ID**: fasttext lid.176.bin, <1ms per segment, reject if lang ∉ {vi, en}
2. Vietnamese character validation (Unicode ranges)
3. Word count bounds
4. Encoding artifact detection (mojibake)
5. Flag (don't reject) missing diacritics — correctable in Phase 5

```python
# Language detection
import fasttext
lid_model = fasttext.load_model("lid.176.bin")

def detect_language(text: str) -> tuple[str, float]:
    predictions = lid_model.predict(text.replace("\n", " "), k=1)
    lang = predictions[0][0].replace("__label__", "")
    confidence = predictions[1][0]
    return lang, confidence  # e.g., ("vi", 0.92)
```

### Step 4: Hallucination Detector (`hallucination-detector.py`)
1. Repeated phrase detection: sliding window, >50% repetition → hallucination
2. Compression ratio bounds (from Whisper metadata)
3. Empty/near-empty transcripts
4. Common Whisper artifacts: "...", "♪", "[Music]", repeated punctuation
5. **New**: single-character-loop detection ("aaaa", "hhhh") — common Whisper failure on noise

### Step 5: Semantic Coherence Check (in `text-validator.py`)
1. Load PhoBERT or similar Vietnamese LM
2. Compute pseudo-perplexity per segment transcript
3. High perplexity = word salad → demote to Silver/Bronze
4. Cache model — load once, score all segments in batch

### Step 6: Cross-Model Validator (`cross-model-validator.py`)
1. Load Whisper-medium (int8, ~2GB VRAM) as second opinion
2. Transcribe same segments
3. Compute CER between Whisper-turbo and Whisper-medium transcripts
4. CER <5% → models agree → **promote to Gold** regardless of individual confidence
5. CER >30% → models disagree strongly → **demote to Bronze**
6. Batch process on single GPU (medium is fast)

```python
# Pseudocode — Cross-model agreement
def cross_validate(turbo_text: str, medium_text: str) -> float:
    cer = jiwer.cer(turbo_text, medium_text)
    return cer  # <0.05 = agree (Gold), >0.30 = disagree (Bronze)
```

### Step 7: Duplicate Detector (`duplicate-detector.py`)
1. MinHash signatures for all transcripts (datasketch library)
2. LSH index for fast near-duplicate lookup (O(1) per query)
3. Cluster duplicates with similarity >85%
4. Per cluster: keep highest-confidence segment as representative
5. Mark others as "duplicate_of: {representative_id}"
6. For training: include max N duplicates per cluster (configurable) to prevent bias

```python
# Pseudocode
from datasketch import MinHash, MinHashLSH

lsh = MinHashLSH(threshold=0.85, num_perm=128)
for seg in segments:
    mh = MinHash(num_perm=128)
    for word in seg.transcript.split():
        mh.update(word.encode('utf-8'))
    lsh.insert(seg.id, mh)
# Query: lsh.query(mh) returns near-duplicate IDs
```

### Step 8: Quality Scorer (`quality-scorer.py`)
1. Combine all signals into single quality object per segment
2. Apply cascade in order (cheapest first, as defined above)
3. Track rejection/demotion reason for each stage — analytics
4. Final combined_score uses calibrated weights from pilot

### Step 9: Tier Assigner (`tier-assigner.py`)
1. Classify each segment using calibrated thresholds
2. Write separate JSONL per tier (gold/silver/bronze/rejected)
3. Generate filtering report: counts, percentages, duration per tier, rejection reasons histogram
4. **New**: per-cluster dedup summary — how many annotation hours saved

### Step 10: Batch Filter (`batch-filter.py`)
1. Load transcript JSONL + segment metadata
2. Run stages in cascade order (early rejection = skip expensive checks)
3. Multiprocessing for audio quality + cross-model (I/O + GPU bound)
4. Text checks on main process (CPU-fast)
5. Write results progressively + final report

## Todo List

### Sub-phase A: Pilot Calibration (run first)
- [ ] Implement pilot-calibrator.py (sample, compute scores, plot distributions)
- [ ] Run pilot on 3% of data
- [ ] Manually label 200 segments (good/bad/unusable)
- [ ] Analyze distributions and set calibrated thresholds
- [ ] Update filtering.yaml with calibrated values

### Sub-phase B: Core Filters
- [ ] Implement audio-quality-analyzer.py (SNR + clipping + bandwidth + echo)
- [ ] Implement hallucination-detector.py with Vietnamese-aware patterns
- [ ] Implement text-validator.py (Vietnamese chars + language ID + coherence)
- [ ] Implement quality-scorer.py (cascade pipeline)
- [ ] Implement tier-assigner.py with stats report
- [ ] Create filtering.yaml config with all new sections

### Sub-phase C: Advanced Filters
- [ ] Implement cross-model-validator.py (Whisper-medium second opinion)
- [ ] Implement duplicate-detector.py (MinHash + LSH clustering)
- [ ] Integrate coherence scoring (PhoBERT perplexity) into text-validator

### Sub-phase D: Integration
- [ ] Implement batch-filter.py (orchestrate full cascade)
- [ ] Create run-filtering.py and run-pilot-calibration.py CLIs
- [ ] Write unit tests (text validator, hallucination detector, cross-model, dedup)
- [ ] Run full pipeline on all data
- [ ] Validate: spot-check 100 segments per tier
- [ ] Generate and review filtering report
- [ ] Estimate annotation hours saved by deduplication

## Success Criteria

- [ ] **Pilot calibration completed** — thresholds data-driven, not arbitrary
- [ ] Gold tier: **>95% correct** (manual spot-check of 100) — higher bar with cross-model validation
- [ ] Silver tier: >60% correct, all are correctable
- [ ] Bronze tier: identifiable issues, worth correcting
- [ ] Rejected: genuinely unusable (noise, silence, hallucinations)
- [ ] Tier distribution: Gold 40-60%, Silver 20-30%, Bronze 10-20%, Rejected <15%
- [ ] **Cross-model validation**: measurable Gold promotion rate (target: +10-15% segments promoted)
- [ ] **Deduplication**: measurable annotation savings (target: 20-40% fewer segments to annotate)
- [ ] **Language ID**: catches >99% of non-Vietnamese junk transcripts
- [ ] Filtering report generated with clear statistics + distribution plots
- [ ] All thresholds configurable without code changes

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Gold threshold too aggressive → too little data | Medium | High | **Pilot calibration** — data-driven thresholds, not guessing |
| Gold threshold too loose → bad data in training | Medium | High | Cross-model validation adds second opinion; spot-check 100 Gold |
| SNR calculation slow on millions of segments | Medium | Medium | Multiprocessing + caching; pre-compute during Phase 2 |
| Vietnamese text validation too strict → false rejects | Medium | Medium | Permissive regex; flag don't reject; allow English code-switching |
| Hallucination patterns miss novel failure modes | Medium | Low | Living list; add patterns as discovered during correction |
| Cross-model (Whisper-medium) adds significant time | Medium | Medium | int8 quantization + batch inference; ~2x time but saves 10x in correction |
| Dedup over-aggressive → removes valid variation | Low | Medium | Similarity 0.85 is conservative; keep N per cluster for training diversity |
| PhoBERT perplexity unreliable on call center slang | Medium | Low | Use as soft signal (demote, not reject); tune threshold via pilot |
| fasttext misclassifies short Vietnamese segments | Medium | Low | Only reject if confidence >0.5 AND lang ∉ {vi, en}; short text gets pass |

## Security Considerations

- Filtered data retains PII — same access controls as source
- Rejected segments should be archived (not deleted) for audit

## Next Steps

→ Phase 5: Send Silver/Bronze tiers to Label Studio for human correction
