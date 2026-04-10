# Phase 6: Dataset Formatting & Curriculum Design

## Context Links
- [Plan Overview](plan.md)
- [Phase 5](phase-05-round-trip-quality-filtering.md) — tiered filtered dataset
- [Phase 2](phase-02-text-corpus-preparation.md) — entity annotations

## Overview
- **Priority**: P1
- **Status**: Pending
- **Effort**: 2d
- **Depends on**: Phase 5 (filtered tiered data)

Package filtered data into HuggingFace Dataset format with curriculum learning metadata. Conversation structure preserved for downstream summarization. Speaker-disjoint splits ensure no data leakage.

## Key Insights
- Curriculum learning order: Easy → Medium → Hard (model learns basics before edge cases)
- Conversation-level integrity: all turns of a conversation stay in same split
- Speaker-disjoint splits: no speaker appears in both train and validation
- Entity density metadata enables entity-weighted loss or entity-focused evaluation
- HuggingFace Dataset format enables seamless integration with transformers Trainer

## Requirements

### Functional
- HuggingFace Dataset with audio + text + metadata columns
- Curriculum tier labels on every sample
- Conversation grouping preserved (conversation_id links turns)
- Speaker-disjoint train/validation split (90/10)
- Entity annotations embedded in metadata
- Dataset card with full provenance documentation

### Non-functional
- Dataset loadable with `datasets.load_from_disk()` in <30s
- Arrow format for efficient random access during training
- Total size manageable on disk (~50-100GB for 100h+ audio)

## Architecture

### Data Flow
```
filtered/{easy,medium,hard}/*.wav + tier_metadata.jsonl + entity annotations
  │
  ├─→ [conversation assembler]  ─→ group turns into conversations
  ├─→ [speaker split]           ─→ train/val with no speaker overlap
  ├─→ [curriculum labeler]      ─→ attach tier + order metadata
  └─→ [HF dataset builder]     ─→ dataset/
        ├── train/
        ├── validation/
        ├── dataset_dict.json
        └── dataset_card.md
```

### Dataset Schema
```python
{
    # Core ASR fields
    "audio": Audio(sampling_rate=16000),  # HF Audio feature
    "text": str,                          # ground truth transcription
    "conversation_id": str,               # group turns
    "turn_index": int,                    # order within conversation
    "speaker_role": str,                  # "agent" | "customer"
    "speaker_id": str,                    # synthetic speaker ID

    # Curriculum fields
    "tier": str,                          # "easy" | "medium" | "hard"
    "curriculum_phase": int,              # 1 (easy), 2 (medium), 3 (hard)
    "wer_strong": float,                  # PhoWhisper-large WER on this sample
    "wer_weak": float,                    # PhoWhisper-medium WER on this sample

    # Quality metadata
    "pesq_score": float,
    "stoi_score": float,
    "speaker_cosine_sim": float,
    "augmentation_profile": str,          # "clean" | "mild" | "heavy"

    # Entity metadata
    "entities": str,                      # JSON string of entity list
    "entity_types": list[str],            # ["PHONE", "MONEY", ...]
    "entity_count": int,
    "entity_match_rate": float,           # from round-trip filter

    # Provenance
    "source": str,                        # "real_pseudo_transcript" | "llm_generated"
    "tts_model": str,                     # "fish-speech" | "voxcpm2" | "viettts"
}
```

### File Structure
```
src/
├── formatting/
│   ├── conversation-assembler.py    # Group turns, verify conversation integrity
│   ├── speaker-split.py             # Speaker-disjoint train/val split
│   ├── curriculum-labeler.py        # Assign curriculum phase + training order
│   ├── hf-dataset-builder.py        # Build HuggingFace Dataset
│   └── dataset-card-generator.py    # Auto-generate dataset card
scripts/
└── run-dataset-formatting.py        # CLI entry point
data/
└── dataset/
    ├── train/
    ├── validation/
    ├── dataset_dict.json
    └── README.md                    # Dataset card
```

## Implementation Steps

### Step 1: Conversation Assembly (0.25d)
1. Create `src/formatting/conversation-assembler.py`:
   ```python
   class ConversationAssembler:
       def assemble(self, tier_metadata: Path) -> list[Conversation]:
           # 1. Load all sample metadata from tier_metadata.jsonl
           # 2. Group by conversation_id
           # 3. Sort turns by turn_index within each conversation
           # 4. Validate: no missing turns (gap detection)
           # 5. If conversation has rejected turns:
           #    - If >30% turns rejected → drop entire conversation
           #    - If ≤30% turns rejected → keep with gap markers
           # 6. Return assembled conversations with all metadata
   ```

### Step 2: Speaker-Disjoint Split (0.5d)
1. Create `src/formatting/speaker-split.py`:
   ```python
   class SpeakerDisjointSplitter:
       def split(
           self,
           conversations: list[Conversation],
           val_ratio: float = 0.10,
       ) -> tuple[list[Conversation], list[Conversation]]:
           # 1. Collect all unique speaker_ids
           # 2. Group conversations by speaker set
           #    (each conversation has 1 agent + 1 customer speaker)
           # 3. Greedy assign speakers to val until val_ratio reached
           #    - All conversations involving val speakers → val set
           #    - Remaining → train set
           # 4. Verify: no speaker overlap between train and val
           # 5. Verify: tier distribution roughly preserved in both splits
           # 6. If tier imbalance >10% relative → swap conversations to balance
   ```

### Step 3: Curriculum Labeling (0.25d)
1. Create `src/formatting/curriculum-labeler.py`:
   ```python
   class CurriculumLabeler:
       def label(self, conversations: list[Conversation]) -> list[Conversation]:
           # Assign curriculum_phase based on tier:
           #   easy → phase 1 (train first)
           #   medium → phase 2
           #   hard → phase 3 (train last)
           #
           # Within each phase, order by:
           #   1. Augmentation: clean before mild before heavy
           #   2. Entity density: simpler (fewer entities) before complex
           #   3. Utterance length: shorter before longer
           #
           # Attach training_order (global sort key) to each sample
   ```

### Step 4: HuggingFace Dataset Build (0.75d)
1. Create `src/formatting/hf-dataset-builder.py`:
   ```python
   from datasets import Dataset, DatasetDict, Audio, Features, Value, Sequence

   class HFDatasetBuilder:
       def build(
           self,
           train_convs: list[Conversation],
           val_convs: list[Conversation],
           output_dir: Path,
       ) -> DatasetDict:
           # 1. Flatten conversations into samples (one row per turn)
           train_rows = self._flatten(train_convs)
           val_rows = self._flatten(val_convs)

           # 2. Define features schema (as above)
           features = Features({
               "audio": Audio(sampling_rate=16000),
               "text": Value("string"),
               "conversation_id": Value("string"),
               "turn_index": Value("int32"),
               "speaker_role": Value("string"),
               "speaker_id": Value("string"),
               "tier": Value("string"),
               "curriculum_phase": Value("int32"),
               "training_order": Value("int64"),
               "wer_strong": Value("float32"),
               "wer_weak": Value("float32"),
               "pesq_score": Value("float32"),
               "stoi_score": Value("float32"),
               "speaker_cosine_sim": Value("float32"),
               "augmentation_profile": Value("string"),
               "entities": Value("string"),  # JSON
               "entity_types": Sequence(Value("string")),
               "entity_count": Value("int32"),
               "entity_match_rate": Value("float32"),
               "source": Value("string"),
               "tts_model": Value("string"),
           })

           # 3. Create Dataset objects
           train_ds = Dataset.from_dict(train_rows, features=features)
           val_ds = Dataset.from_dict(val_rows, features=features)

           # 4. Sort train by training_order (curriculum)
           train_ds = train_ds.sort("training_order")

           # 5. Save to disk
           ds = DatasetDict({"train": train_ds, "validation": val_ds})
           ds.save_to_disk(output_dir)
           return ds
   ```

### Step 5: Dataset Card (0.25d)
1. Create `src/formatting/dataset-card-generator.py`:
   ```python
   def generate_card(ds: DatasetDict, filter_report: dict, output: Path):
       # Auto-generate README.md with:
       # - Dataset description and purpose
       # - Generation pipeline summary
       # - Statistics: samples, hours, speakers, entity distribution
       # - Tier distribution
       # - Train/val split details
       # - Known limitations (synthetic data, expected real-audio gap)
       # - License and provenance
       # - Intended use: fine-tuning ASR for Vietnamese call center
   ```

## Todo List

- [ ] 6.1 Implement conversation-assembler.py
- [ ] 6.2 Implement speaker-split.py with speaker-disjoint logic
- [ ] 6.3 Implement curriculum-labeler.py with phase + ordering
- [ ] 6.4 Implement hf-dataset-builder.py with full schema
- [ ] 6.5 Implement dataset-card-generator.py
- [ ] 6.6 Create run-dataset-formatting.py CLI
- [ ] 6.7 Build dataset from filtered data
- [ ] 6.8 Validate: load dataset, check schema, verify no speaker overlap
- [ ] 6.9 Print dataset statistics: hours, samples, tier distribution
- [ ] 6.10 Generate and review dataset card

## Success Criteria
- Dataset loads without errors via `datasets.load_from_disk()`
- Zero speaker overlap between train and validation
- Curriculum ordering verified: all phase-1 samples before phase-2 before phase-3
- Conversation integrity: no orphaned turns, turn_index sequential within conversation
- Tier distribution in val within 10% relative of train distribution
- Dataset card accurately reflects all statistics

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Arrow format too large for disk | Use audio file paths instead of embedded audio if >200GB |
| Speaker split creates severe tier imbalance | Swap conversations between splits to restore balance |
| Conversations with missing turns confuse training | Mark gaps explicitly; filter incomplete conversations if >30% missing |
| HF Dataset version incompatibility | Pin `datasets` version in pyproject.toml |

## Security Considerations
- Dataset card explicitly states: synthetic data only, no real customer audio
- No real audio file paths in dataset metadata
- Entity values in dataset are LLM-generated, not real PII

## Next Steps
- Phase 7 uses dataset directly for LoRA fine-tuning with curriculum schedule
- Curriculum phases map to training stages (epochs or step ranges)
