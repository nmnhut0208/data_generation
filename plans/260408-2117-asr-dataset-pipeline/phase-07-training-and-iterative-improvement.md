---
phase: 7
title: "Training & Iterative Improvement"
status: Pending
priority: P1
effort: 7d
depends_on: [6]
---

# Phase 7: Training & Iterative Improvement

## Context Links
- [Plan Overview](plan.md)
- [Phase 6: Data Formatting](phase-06-data-formatting-and-augmentation.md) (input)
- [Phase 3: Auto-Transcription](phase-03-auto-transcription-pipeline.md) (re-used in Round 2)

## Overview

Fine-tune Whisper-large-v3 with LoRA on the corrected dataset. Evaluate on held-out test + private test set. Then run semi-supervised iteration: re-label remaining data with improved model, correct highest-uncertainty samples, retrain. Target: WER 15% → 10% → 7-8%.

## Key Insights

- For call center summarization: evaluate on **entity-level metrics** alongside WER
- Entity Error Rate (EER): % of entities incorrectly transcribed
- Summarization-aware evaluation: run LLM summary on ASR output, compare with summary from ground-truth transcript
- LoRA fine-tuning: trains <1% of parameters, fits in 24GB VRAM, 80% of full fine-tune quality
- Whisper fine-tuning uses `Seq2SeqTrainer` with `WhisperProcessor` for feature extraction + tokenization
- Mixed precision (fp16/bf16) halves memory, doubles throughput
- Gradient checkpointing trades compute for memory — enables larger batch sizes
- Semi-supervised iteration gives 30-50% WER reduction per round (diminishing returns after 2 rounds)
- Active learning: re-label with improved model, sort by uncertainty, prioritize human correction on hardest samples
- Private test set must NEVER be in training data — track provenance carefully

## Requirements

### Functional
- FR1: Fine-tune Whisper-large-v3 with LoRA adapters
- FR2: Multi-GPU distributed training (4 GPUs, DDP or FSDP)
- FR3: Evaluate on validation set during training (WER metric)
- FR4: Evaluate on held-out test set and private test set
- FR5: Semi-supervised Round 2: re-label with improved model → correct → retrain
- FR6: Active learning: rank unlabeled segments by model uncertainty for prioritized correction
- FR7: Export final model (LoRA merged or adapter format)
- FR8: Training logs and experiment tracking
- FR9: Compute Entity Error Rate (EER) on test set
- FR10: Evaluate summarization impact: LLM summary quality with ASR output vs ground truth

### Non-Functional
- NFR1: Training: <24 hours per round on 4 GPUs for 500h of data
- NFR2: VRAM: <24GB per GPU with LoRA + gradient checkpointing
- NFR3: WER target: Round 1 ≤10%, Round 2 ≤8%

## Architecture

### Module Structure

```
src/asr_dataset/
├── training/
│   ├── __init__.py
│   ├── whisper-finetuner.py       # Training loop setup
│   ├── lora-config.py             # LoRA adapter configuration
│   ├── data-collator.py           # WhisperDataCollator
│   ├── metrics-calculator.py      # WER/CER computation
│   ├── model-exporter.py          # Merge LoRA + export
│   └── active-learner.py          # Uncertainty ranking for Round 2
scripts/
├── run-training.py
├── run-evaluation.py
├── run-relabel.py                  # Re-label with improved model
└── run-active-learning.py
configs/
├── training.yaml
└── training-round2.yaml
```

### Data Flow

#### Round 1
```
dataset/train + dataset/validation
  → whisper-finetuner.py (LoRA fine-tune)
  → model checkpoints + training logs
  → run-evaluation.py (WER on test + private test)
  → models/round1/
```

#### Round 2 (Semi-Supervised)
```
models/round1/ + remaining unlabeled segments
  → run-relabel.py (re-transcribe with improved model)
  → active-learner.py (rank by uncertainty)
  → [Human correction of top-uncertainty samples]
  → Merge new corrections with Round 1 training data
  → Re-run Phase 6 formatting
  → whisper-finetuner.py (Round 2 training)
  → models/round2/
  → run-evaluation.py (final WER)
```

### Configuration (configs/training.yaml)

```yaml
model:
  name: "openai/whisper-large-v3"
  language: "vi"
  task: "transcribe"

lora:
  r: 32                          # rank
  lora_alpha: 64                 # scaling factor
  lora_dropout: 0.05
  target_modules:                # attention + feed-forward for better domain adaptation
    - "q_proj"
    - "v_proj"
    - "k_proj"
    - "o_proj"
    - "fc1"                        # feed-forward layer 1 — important for domain-specific features
    - "fc2"                        # feed-forward layer 2
  bias: "none"

training:
  output_dir: "models/round1"
  num_train_epochs: 3
  per_device_train_batch_size: 8
  per_device_eval_batch_size: 8
  gradient_accumulation_steps: 2  # effective batch = 8*4GPUs*2 = 64
  learning_rate: 1.0e-4
  warmup_steps: 500
  weight_decay: 0.01
  fp16: true                     # or bf16 if supported
  gradient_checkpointing: true
  evaluation_strategy: "steps"
  eval_steps: 500
  save_strategy: "steps"
  save_steps: 500
  save_total_limit: 3
  logging_steps: 50
  load_best_model_at_end: true
  metric_for_best_model: "wer"
  greater_is_better: false
  dataloader_num_workers: 4
  remove_unused_columns: false
  label_names: ["labels"]

  # Distributed training
  ddp_find_unused_parameters: false

generation:
  max_new_tokens: 448
  forced_decoder_ids: null       # set by processor for Vietnamese
  suppress_tokens: null

active_learning:
  uncertainty_metric: "entropy"   # or "margin", "least_confident"
  top_k_for_correction: 5000     # correct top-5000 most uncertain
  relabel_batch_size: 32

evaluation:
  metrics: ["wer", "cer", "entity_f1", "entity_recall"]
  entity_types: ["PERSON", "PHONE", "MONEY", "DATE", "PRODUCT"]
  # Optional: LLM summary comparison
  summary_eval:
    enabled: false  # enable after ASR is trained
    llm_model: "gpt-4o-mini"  # or claude-haiku
    reference_summaries: "data/reference_summaries/"
```

### Round 2 Config Override (configs/training-round2.yaml)

```yaml
# Inherits from training.yaml, overrides:
training:
  output_dir: "models/round2"
  num_train_epochs: 2            # fewer epochs (more data)
  learning_rate: 5.0e-5          # lower LR for refinement
  warmup_steps: 200

lora:
  # Start from Round 1 adapter, continue training
  resume_from: "models/round1/best"
```

## Related Code Files

### Files to Create
- `src/asr_dataset/training/__init__.py`
- `src/asr_dataset/training/whisper-finetuner.py`
- `src/asr_dataset/training/lora-config.py`
- `src/asr_dataset/training/data-collator.py`
- `src/asr_dataset/training/metrics-calculator.py`
- `src/asr_dataset/training/model-exporter.py`
- `src/asr_dataset/training/active-learner.py`
- `scripts/run-training.py`
- `scripts/run-evaluation.py`
- `scripts/run-relabel.py`
- `scripts/run-active-learning.py`
- `configs/training.yaml`
- `configs/training-round2.yaml`
- `tests/test_training/test_data_collator.py`
- `tests/test_training/test_metrics_calculator.py`

## Implementation Steps

### Step 1: Data Collator (`data-collator.py`)
1. Subclass `WhisperProcessor` for feature extraction (log-mel spectrogram)
2. Pad audio features to batch max length
3. Pad labels (token IDs) with -100 for loss masking
4. Handle `WhisperTokenizer` special tokens (language, task, timestamps)

```python
# Pseudocode
@dataclass
class WhisperDataCollator:
    processor: WhisperProcessor

    def __call__(self, features: list[dict]) -> dict:
        audio_features = [f["input_features"] for f in features]
        label_features = [f["labels"] for f in features]

        batch = self.processor.feature_extractor.pad(
            audio_features, return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )
        batch["labels"] = labels
        return batch
```

### Step 2: LoRA Config (`lora-config.py`)
1. Define LoRA configuration using `peft.LoraConfig`
2. Apply to Whisper encoder + decoder attention layers
3. Freeze all other parameters
4. Log trainable parameter count (should be <1% of total)

### Step 3: Metrics Calculator (`metrics-calculator.py`)
1. Compute WER and CER using `evaluate` library or `jiwer`
2. Vietnamese-specific: normalize before comparison (NFC, lowercase)
3. Log per-sample errors for analysis
4. Compute entity-level metrics (EER, entity F1, entity recall per type)

```python
def compute_entity_metrics(pred_entities, ref_entities) -> dict:
    """Compare detected entities in prediction vs reference."""
    # Exact match
    exact_matches = len(set(pred_entities) & set(ref_entities))
    precision = exact_matches / len(pred_entities) if pred_entities else 0
    recall = exact_matches / len(ref_entities) if ref_entities else 0
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    return {"entity_precision": precision, "entity_recall": recall, "entity_f1": f1}
```

```python
# Pseudocode
def compute_metrics(pred) -> dict:
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    # Normalize Vietnamese text before comparison
    pred_str = [normalize_vietnamese(s) for s in pred_str]
    label_str = [normalize_vietnamese(s) for s in label_str]

    wer = jiwer.wer(label_str, pred_str)
    cer = jiwer.cer(label_str, pred_str)
    return {"wer": wer, "cer": cer}
```

### Step 4: Whisper Fine-tuner (`whisper-finetuner.py`)
1. Load pretrained Whisper-large-v3 + processor
2. Apply LoRA adapters
3. Load HuggingFace Dataset from Phase 6
4. Preprocess: extract features + tokenize labels
5. Configure `Seq2SeqTrainer` with all training args
6. Launch distributed training with `accelerate`

### Step 5: Model Exporter (`model-exporter.py`)
1. Merge LoRA weights into base model: `model.merge_and_unload()`
2. Save merged model for inference
3. Also save adapter-only for smaller distribution
4. Test inference on 10 samples to verify export correctness

### Step 6: Evaluation Script (`scripts/run-evaluation.py`)
1. Load fine-tuned model
2. Run inference on test set + private test set
3. Compute WER, CER, per-sample errors
4. Generate error analysis: most common error types, worst-performing segments
5. Compare with baseline (pre-fine-tune Whisper)

### Step 7: Active Learner (`active-learner.py`)
1. Re-transcribe unlabeled segments with Round 1 model
2. Compute uncertainty per segment:
   - **Entropy**: avg token entropy from decoder logits
   - **Margin**: difference between top-1 and top-2 token probabilities
3. Rank segments by uncertainty (descending)
4. Select top-K for human correction
5. Output: prioritized list for Label Studio import

### Step 8: Round 2 Semi-Supervised Loop
1. Re-label remaining data with Round 1 model (re-use Phase 3 pipeline)
2. Run active learner to select top-5000 uncertain segments
3. Send to Label Studio for correction (re-use Phase 5 pipeline)
4. Merge new corrections with Round 1 training data
5. Re-format dataset (re-use Phase 6)
6. Train Round 2 with lower LR, fewer epochs, resume from Round 1 adapter
7. Evaluate and compare

## Todo List

- [ ] Implement data-collator.py
- [ ] Implement lora-config.py
- [ ] Implement metrics-calculator.py (WER/CER with Vietnamese normalization)
- [ ] Implement whisper-finetuner.py
- [ ] Create training.yaml config
- [ ] Create run-training.py with accelerate launcher
- [ ] Run Round 1 training
- [ ] Implement model-exporter.py
- [ ] Create run-evaluation.py
- [ ] Evaluate Round 1 on test + private test set
- [ ] Implement active-learner.py
- [ ] Create run-relabel.py
- [ ] Run Round 2: re-label → correct → retrain
- [ ] Evaluate Round 2 (final model)
- [ ] Export final model (merged LoRA)
- [ ] Write tests for data collator and metrics

## Success Criteria

- [ ] Round 1 WER ≤10% on validation set
- [ ] Round 2 WER ≤8% on validation set
- [ ] Private test set WER improvement over baseline ≥40% relative
- [ ] Training completes in <24h per round on 4 GPUs
- [ ] VRAM usage <24GB per GPU
- [ ] No test data leakage (verified: private test speakers not in training)
- [ ] Model exports correctly and produces valid transcripts
- [ ] Active learning selects genuinely hard samples (manual verify 50)
- [ ] Entity F1 score > 0.85 on test set
- [ ] Entity Recall > 0.90 for MONEY and PHONE types (critical for summaries)
- [ ] LLM summary quality (ROUGE-L) within 5% of ground-truth-transcript summary

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Overfitting on small dataset | Medium | High | LoRA regularization, early stopping, monitor train/val gap |
| WER plateau above 10% | Medium | Medium | Try full fine-tune (if VRAM allows), add more data via Round 2 |
| GPU OOM during training | Medium | High | Gradient checkpointing, reduce batch size, use int8 optimizer |
| LoRA adapter corrupted/incompatible | Low | High | Version-pin peft + transformers, save both adapter and merged |
| Private test set accidentally in training | Low | Critical | Separate storage, provenance tracking, verify speaker IDs |
| Semi-supervised iteration amplifies errors | Medium | Medium | Only add high-confidence re-labeled data; human-correct uncertain ones |

## Security Considerations

- Model weights may memorize PII from training data — do not publish model publicly
- Private test set is confidential — restricted access, separate storage
- Training logs may contain transcript snippets — treat as sensitive

## Rollback Plan

- Round 1 → revert to baseline Whisper-large-v3 (no fine-tuning)
- Round 2 → revert to Round 1 model (keep Round 1 checkpoint)
- Each training run saves top-3 checkpoints for recovery

## Next Steps

After Round 2:
- Benchmark against commercial Vietnamese ASR APIs (Google, Azure)
- Consider full fine-tune if LoRA plateaus
- Evaluate streaming inference for production deployment (Zipformer alternative)
- Continuous improvement: add new call data monthly, retrain quarterly
