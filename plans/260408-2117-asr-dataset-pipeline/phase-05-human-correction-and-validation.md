---
phase: 5
title: "Human Correction & Validation"
status: Pending
priority: P1
effort: 14d
depends_on: [4]
---

# Phase 5: Human Correction & Validation

## Context Links
- [Plan Overview](plan.md)
- [Phase 4: Quality Filtering](phase-04-quality-filtering-and-tiering.md) (input)
- [Phase 6: Data Formatting](phase-06-data-formatting-and-augmentation.md) (next)

## Overview

Set up Label Studio for human correction of Silver/Bronze transcripts and spot-checking Gold tier. This is the critical path bottleneck (~14 days, ~750 annotation hours). The goal is to produce verified ground-truth transcripts for training.

## Key Insights

- Label Studio is open-source, self-hosted, supports audio transcription with waveform display
- Prioritize Silver tier — highest ROI (correctable, moderate volume)
- Gold tier spot-check (5-10%) catches systematic errors the confidence filter missed
- Vietnamese annotators need: native fluency, familiarity with call center terminology, consistent diacritics
- Inter-annotator agreement (IAA) on 5% overlap set measures annotation quality
- Pre-filling transcripts (auto-label then correct) is 3-5x faster than transcribing from scratch
- For call center summarization: annotators should focus on **entity correction** first, then general text
- Entity annotation: highlight and verify key entities (names, numbers, dates, products) in transcript
- Priority order: Platinum entities → Silver entities → Bronze entities → Silver general → Gold spot-check

## Requirements

### Functional
- FR1: Deploy Label Studio instance with audio transcription interface
- FR2: Import Silver + Bronze segments with pre-filled auto-transcripts
- FR3: Import 5-10% random sample of Gold tier for spot-check
- FR4: Annotator workflow: listen to audio, correct transcript, flag issues
- FR5: Export corrected transcripts in JSONL format
- FR6: Track annotation progress and quality metrics
- FR7: Inter-annotator agreement on 5% overlap set
- FR8: Annotation guidelines document for Vietnamese ASR

### Non-Functional
- NFR1: Label Studio handles 100K+ tasks without performance issues
- NFR2: Audio playback latency <1s
- NFR3: Export is reproducible and version-controlled

## Architecture

### Module Structure

```
src/asr_dataset/
├── correction/
│   ├── __init__.py
│   ├── label-studio-importer.py    # Format and import tasks
│   ├── label-studio-exporter.py    # Export and merge corrections
│   ├── gold-sampler.py             # Random sample Gold for spot-check
│   ├── iaa-calculator.py           # Inter-annotator agreement
│   └── correction-merger.py        # Merge corrections with Gold tier
scripts/
├── run-import-to-label-studio.py
├── run-export-from-label-studio.py
└── run-iaa-report.py
configs/
└── correction.yaml
docs/
└── annotation-guidelines-vietnamese.md
```

### Data Flow

```
filtered/platinum.jsonl + filtered/silver.jsonl + filtered/bronze.jsonl + filtered/gold.jsonl
  → gold-sampler.py (sample 5-10% of Gold)
  → label-studio-importer.py (create tasks with pre-filled transcripts)
  → [Label Studio — human correction]
  │   ├── Platinum tasks: entity-only verification (fast track — verify highlighted entities, skip general text)
  │   ├── Silver tasks: full correction with entity priority
  │   ├── Bronze tasks: full correction or discard
  │   └── Gold sample: spot-check only
  → label-studio-exporter.py (export corrected transcripts)
  → iaa-calculator.py (quality check)
  → correction-merger.py (merge corrected + unchecked Gold + verified Platinum)
  → corrected/
      ├── corrected-transcripts.jsonl
      └── correction-report.json
```

### Label Studio Task Format

```json
{
  "data": {
    "audio": "/data/local-files/?d=segments/call_001/call_001_seg_0042.wav",
    "segment_id": "call_001_seg_0042",
    "tier": "silver",
    "auto_transcript": "xin chào, tôi muốn hỏi về gói cước internet",
    "confidence_score": 0.68,
    "speaker_id": "SPEAKER_01",
    "duration": 23.4
  },
  "predictions": [{
    "result": [{
      "from_name": "transcription",
      "to_name": "audio",
      "type": "textarea",
      "value": {"text": ["xin chào, tôi muốn hỏi về gói cước internet"]}
    }]
  }]
}
```

### Label Studio Template (XML)

```xml
<View>
  <Header value="Segment: $segment_id | Speaker: $speaker_id | Tier: $tier"/>
  <Audio name="audio" value="$audio" zoom="true" speed="true"/>
  <Header value="Auto-transcript (edit below):"/>
  <TextArea name="transcription" toName="audio"
            rows="3" editable="true" maxSubmissions="1"/>
  <Header value="Entity verification (mark key entities):"/>
  <Labels name="entities" toName="transcription">
    <Label value="PERSON" background="#ff9800"/>
    <Label value="PHONE" background="#2196f3"/>
    <Label value="MONEY" background="#4caf50"/>
    <Label value="DATE" background="#9c27b0"/>
    <Label value="PRODUCT" background="#f44336"/>
    <Label value="ADDRESS" background="#795548"/>
  </Labels>
  <Choices name="quality_flag" toName="audio" choice="multiple">
    <Choice value="correct_as_is"/>
    <Choice value="entity_corrected"/>
    <Choice value="major_corrections"/>
    <Choice value="unintelligible"/>
  </Choices>
</View>
```

### Configuration (configs/correction.yaml)

```yaml
label_studio:
  url: "http://localhost:8080"
  api_key: "${LABEL_STUDIO_API_KEY}"
  project_name: "Vietnamese ASR Correction"
  local_files_root: "/data/segments"  # mount path for audio files

import:
  platinum: true                   # entity-only verification (fast track)
  silver: true
  bronze: true
  gold_sample_ratio: 0.07        # 7% of Gold for spot-check
  gold_sample_seed: 42           # reproducible sampling
  batch_size: 500                # tasks per import batch

export:
  format: "JSON"
  include_predictions: false     # only human annotations

quality:
  iaa_overlap_ratio: 0.05       # 5% of tasks assigned to 2+ annotators
  min_iaa_agreement: 0.85       # CER-based agreement threshold
  flag_review_threshold: 0.5    # re-review if annotator flags >50% as unintelligible
```

## Related Code Files

### Files to Create
- `src/asr_dataset/correction/__init__.py`
- `src/asr_dataset/correction/label-studio-importer.py`
- `src/asr_dataset/correction/label-studio-exporter.py`
- `src/asr_dataset/correction/gold-sampler.py`
- `src/asr_dataset/correction/iaa-calculator.py`
- `src/asr_dataset/correction/correction-merger.py`
- `scripts/run-import-to-label-studio.py`
- `scripts/run-export-from-label-studio.py`
- `scripts/run-iaa-report.py`
- `configs/correction.yaml`
- `docs/annotation-guidelines-vietnamese.md`

## Implementation Steps

### Step 1: Label Studio Setup
1. Add `label-studio` to dev dependencies in pyproject.toml
2. Create Docker Compose service for Label Studio (persistent storage)
3. Configure local file serving for audio segments
4. Create project with XML template above
5. Document setup in README

### Step 2: Gold Sampler (`gold-sampler.py`)
1. Load gold.jsonl
2. Stratified random sample: 7% overall, ensure speaker diversity
3. Use fixed seed for reproducibility
4. Output: gold-sample.jsonl for import

### Step 3: Label Studio Importer (`label-studio-importer.py`)
1. Read tiered JSONL files (silver, bronze, gold-sample)
2. Convert to Label Studio task format with pre-filled predictions
3. Import via Label Studio API in batches (500/batch)
4. Assign overlap set (5% of tasks) to multiple annotators for IAA
5. Track import IDs for later export matching

```python
# Pseudocode
def import_tasks(jsonl_path: Path, project_id: int, tier: str):
    tasks = []
    for record in read_jsonl(jsonl_path):
        task = {
            "data": {
                "audio": f"/data/local-files/?d={record['segment_file']}",
                "segment_id": record["segment_id"],
                "tier": tier,
                "auto_transcript": record["transcript"],
                "confidence_score": record["confidence"]["combined_score"],
            },
            "predictions": [{
                "result": [{
                    "from_name": "transcription",
                    "to_name": "audio",
                    "type": "textarea",
                    "value": {"text": [record["transcript"]]}
                }]
            }]
        }
        tasks.append(task)
    # Batch import via API
    ls_client.import_tasks(project_id, tasks, batch_size=500)
```

### Step 4: Label Studio Exporter (`label-studio-exporter.py`)
1. Export completed annotations via API
2. Parse annotation results, extract corrected transcript + quality flags
3. Match back to segment_id
4. Compute correction statistics: % changed, avg edit distance

### Step 5: IAA Calculator (`iaa-calculator.py`)
1. Identify overlap set (tasks with 2+ annotations)
2. Compute Character Error Rate (CER) between annotator pairs
3. Agreement = 1 - avg_CER; target >0.85
4. Flag annotators with consistently low agreement for retraining/review

### Step 6: Correction Merger (`correction-merger.py`)
1. Merge corrected transcripts (Silver/Bronze) with unchecked Gold
2. For spot-checked Gold: replace transcript if corrected, flag if quality issues found
3. If Gold spot-check error rate >10%: re-evaluate Gold threshold (feed back to Phase 4)
4. Output: unified corrected-transcripts.jsonl

### Step 7: Annotation Guidelines Document
Create `docs/annotation-guidelines-vietnamese.md`:
- Vietnamese orthography rules (diacritics are mandatory)
- Code-switching conventions (keep English words as-is)
- Number/date formatting rules
- Filler word handling ("ừ", "à", "ờ" — keep them)
- Overlapping speech notation
- Unintelligible segment marking convention
- Examples of common Whisper errors in Vietnamese
- **Entity accuracy is #1 priority** — verify every name, phone number, amount, date
- If entity is unclear in audio, flag as "uncertain_entity" rather than guessing

## Todo List

- [ ] Set up Label Studio (Docker Compose or pip install)
- [ ] Create Label Studio project with XML template
- [ ] Implement gold-sampler.py
- [ ] Implement label-studio-importer.py
- [ ] Write annotation guidelines document
- [ ] Import Silver + Bronze + Gold sample tasks
- [ ] Monitor annotation progress daily
- [ ] Implement label-studio-exporter.py
- [ ] Implement iaa-calculator.py
- [ ] Run IAA report at 20% completion checkpoint
- [ ] Implement correction-merger.py
- [ ] Export and merge all corrections
- [ ] Evaluate Gold spot-check error rate

## Success Criteria

- [ ] All Silver/Bronze tasks annotated
- [ ] Gold spot-check: <10% error rate (validates Phase 4 thresholds)
- [ ] IAA >0.85 on overlap set
- [ ] Corrected transcripts exported and merged
- [ ] Annotation guidelines document reviewed by Vietnamese linguist
- [ ] Correction report generated with edit distance statistics

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Annotator bottleneck — not enough hours | High | Critical | Start recruiting early; pre-fill reduces time 3-5x |
| Low annotator quality / inconsistency | Medium | High | IAA monitoring, guidelines doc, 20% checkpoint review |
| Label Studio performance with 100K+ tasks | Medium | Medium | Paginate imports, use filters; LS handles 500K+ tasks |
| Gold spot-check reveals high error rate | Medium | High | Re-tune Phase 4 thresholds, re-filter, accept more into Silver |
| Audio playback issues in Label Studio | Low | Medium | Ensure WAV format, test browser compatibility |

## Security Considerations

- Label Studio access restricted to authorized annotators only
- Audio data contains PII — annotators must sign NDA
- Label Studio instance should not be publicly accessible (VPN/firewall)
- Export data encrypted at rest

## Next Steps

→ Phase 6: Format corrected dataset for Whisper fine-tuning (HuggingFace Datasets format)
