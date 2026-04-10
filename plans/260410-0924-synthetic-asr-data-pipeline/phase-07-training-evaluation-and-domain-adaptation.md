# Phase 7: Training, Evaluation & Domain Adaptation

## Context Links
- [Plan Overview](plan.md)
- [Phase 6](phase-06-dataset-formatting-and-curriculum-design.md) — formatted dataset with curriculum
- [Phase 5](phase-05-round-trip-quality-filtering.md) — filtering report for tier weights

## Overview
- **Priority**: P1
- **Status**: Pending
- **Effort**: 5d
- **Depends on**: Phase 6 (formatted dataset)

LoRA fine-tune PhoWhisper-large on synthetic data with curriculum learning. The ONLY metric that matters is performance on the REAL private test set. This phase includes domain adaptation strategies for closing the synthetic→real gap.

## Key Insights
- Synthetic→real gap is expected (3-8% WER). Plan for it, don't be surprised by it.
- Curriculum learning: Easy→Medium→Hard prevents the model from overfitting to noise before learning Vietnamese phonetics
- LoRA on fc1/fc2 + attention (same as old plan) — proven effective, low VRAM
- Entity-level evaluation matters more than WER for summarization downstream
- Domain adaptation loop: if gap too large, improve augmentation (Phase 4) and re-filter (Phase 5), don't just train longer
- Semi-supervised Round 2: use fine-tuned model to re-transcribe real audio → better pseudo-transcripts → better TTS → retrain

## Requirements

### Functional
- LoRA fine-tune PhoWhisper-large with curriculum schedule. PhoWhisper is already adapted on 844h Vietnamese diverse accents — further fine-tuning adapts it to call center domain.
- 3-phase curriculum: Easy only → add Medium → add Hard
- Evaluate on real private test set after each curriculum phase
- Entity-level metrics: Entity F1, per-type accuracy (PHONE, MONEY, PERSON, DATE, ADDRESS)
- Use small real audio subset as **validation set** (inference only, not training) → measure synthetic→real gap early during training, not just at final eval
- Gap analysis: synthetic-val WER vs real-val WER vs real-test WER
- Domain adaptation: augmentation tuning if gap >5%
- Semi-supervised Round 2 pipeline
- Summary-aware evaluation: run LLM summarization on ASR output, compare with summary from ground truth text using ROUGE-L and BERTScore
- Intent preservation accuracy: classify intent from ASR output, compare with ground truth intent
- Numeric precision metrics: PHONE exact match, MONEY within ±5%

### Non-functional
- Training: <48h on 2 GPUs for full curriculum
- VRAM: <24GB per GPU (LoRA + gradient checkpointing)
- Checkpoint every 1000 steps for recovery
- Reproducible: fixed seeds, logged hyperparameters

## Architecture

### Training Flow
```
Phase 1 (Curriculum: Easy)
  Dataset: Easy tier only (~60% of data)
  Validation: real audio subset (inference only — NOT in training data)
  Epochs: 3
  LR: 1e-4
  Whisper initial_prompt: "Cuộc gọi tổng đài hỗ trợ khách hàng tiếng Việt"
  → Checkpoint → Eval on real validation + real test → Log WER/Entity F1/ROUGE-L
  
Phase 2 (Curriculum: + Medium)
  Dataset: Easy + Medium (~85% of data)
  Resume from Phase 1 checkpoint
  Epochs: 2
  LR: 5e-5 (halved)
  → Checkpoint → Eval on real test set → Log WER/Entity F1

Phase 3 (Curriculum: + Hard)
  Dataset: All tiers (100%)
  Resume from Phase 2 checkpoint
  Epochs: 2
  LR: 2e-5 (halved again)
  → Final checkpoint → Eval on real test set → Log WER/Entity F1
```

### Domain Adaptation Loop (if gap >5%)
```
Real val WER - Synthetic val WER > 5%?  (detected early via real validation set)
  → Analyze errors: what does model get wrong on real but right on synthetic?
  → Common causes:
     1. Noise mismatch → tune Phase 4 augmentation profiles
     2. Speaker mismatch → add more diverse TTS speakers (Phase 3)
     3. Vocabulary gap → add more LLM-generated scripts (Phase 2)
     4. Codec mismatch → match real codec profile more closely (Phase 4)
  → Re-run Phases 4-7 with tuned parameters
```

### Semi-Supervised Round 2
```
Fine-tuned Whisper (Round 1)
  → Re-transcribe real audio (inference only)
  → Better pseudo-transcripts (lower WER than Whisper base)
  → Feed back to Phase 2 (improved text corpus)
  → Re-generate TTS (Phase 3) with better scripts
  → Re-filter (Phase 5) — target model is now different
  → Retrain (Phase 7 Round 2)
  → Expected: 1-3% WER improvement per round
```

### File Structure
```
src/
├── training/
│   ├── lora-config.py               # LoRA hyperparameters
│   ├── curriculum-trainer.py        # Curriculum-aware training loop
│   ├── whisper-data-collator.py     # Collate audio + text for Whisper
│   └── training-callbacks.py        # Custom callbacks (logging, eval triggers)
├── evaluation/
│   ├── real-test-evaluator.py       # Evaluate on real private test set
│   ├── entity-evaluator.py          # Entity-level F1 metrics
│   ├── gap-analyzer.py              # Synthetic vs real performance gap
│   └── error-analyzer.py            # Categorize error types
├── adaptation/
│   ├── adaptation-recommender.py    # Recommend parameter changes based on gap
│   └── semi-supervised-loop.py      # Round 2 orchestration
scripts/
├── run-training.py                  # CLI entry point
├── run-evaluation.py                # CLI for standalone evaluation
└── run-adaptation.py                # CLI for domain adaptation loop
data/
├── checkpoints/                     # Model checkpoints per curriculum phase
├── eval_results/                    # Evaluation outputs
└── logs/                            # Training logs (TensorBoard)
```

## Implementation Steps

### Step 1: LoRA Configuration (0.25d)
1. Create `src/training/lora-config.py`:
   ```python
   from peft import LoraConfig, TaskType

   def get_lora_config() -> LoraConfig:
       return LoraConfig(
           r=32,
           lora_alpha=64,
           target_modules=[
               "q_proj", "v_proj", "k_proj", "o_proj",  # attention
               "fc1", "fc2",                              # MLP layers
           ],
           lora_dropout=0.05,
           bias="none",
           task_type=TaskType.SEQ_2_SEQ_LM,  # Whisper is encoder-decoder
       )
       # LoRA params: ~25M trainable (vs 1.5B total) = 1.7%
       # VRAM: ~12GB with gradient checkpointing (fits single 24GB GPU)
   ```

### Step 2: Data Collator (0.25d)
1. Create `src/training/whisper-data-collator.py`:
   ```python
   class WhisperDataCollator:
       def __init__(self, processor):
           self.processor = processor

       def __call__(self, features: list[dict]) -> dict:
           # 1. Extract audio arrays, pad to max length in batch
           audio = [f["audio"]["array"] for f in features]
           input_features = self.processor.feature_extractor(
               audio, sampling_rate=16000, return_tensors="pt", padding=True
           )
           # 2. Tokenize text labels
           labels = self.processor.tokenizer(
               [f["text"] for f in features],
               return_tensors="pt", padding=True
           )
           # 3. Replace padding token id with -100 (ignore in loss)
           labels["input_ids"][labels["input_ids"] == self.processor.tokenizer.pad_token_id] = -100
           
           return {
               "input_features": input_features.input_features,
               "labels": labels.input_ids,
           }
   ```

### Step 3: Curriculum Trainer (1.5d)
1. Create `src/training/curriculum-trainer.py`:
   ```python
   class CurriculumTrainer:
       def __init__(self, config: TrainingConfig):
           self.model = self._load_model(config)
           self.processor = WhisperProcessor.from_pretrained(config.model_name)
           self.dataset = load_from_disk(config.dataset_path)

       def _load_model(self, config):
           # config.model_name defaults to "vinai/PhoWhisper-large"
           model = WhisperForConditionalGeneration.from_pretrained(config.model_name)
           model.config.forced_decoder_ids = None  # allow free generation
           model.config.suppress_tokens = []
           # Set Vietnamese as target language
           model.generation_config.language = "vi"
           model.generation_config.task = "transcribe"
           # Apply LoRA
           lora_config = get_lora_config()
           model = get_peft_model(model, lora_config)
           model.print_trainable_parameters()
           return model

       def train(self) -> dict:
           results = {}
           phases = [
               CurriculumPhase(
                   name="easy", filter=lambda x: x["curriculum_phase"] == 1,
                   epochs=3, lr=1e-4
               ),
               CurriculumPhase(
                   name="medium", filter=lambda x: x["curriculum_phase"] <= 2,
                   epochs=2, lr=5e-5
               ),
               CurriculumPhase(
                   name="hard", filter=lambda x: True,  # all data
                   epochs=2, lr=2e-5
               ),
           ]

           for phase in phases:
               print(f"=== Curriculum Phase: {phase.name} ===")
               train_subset = self.dataset["train"].filter(phase.filter)
               print(f"Training samples: {len(train_subset)}")

               training_args = Seq2SeqTrainingArguments(
                   output_dir=f"data/checkpoints/{phase.name}",
                   per_device_train_batch_size=8,
                   gradient_accumulation_steps=4,  # effective batch 32
                   learning_rate=phase.lr,
                   lr_scheduler_type="cosine",
                   warmup_ratio=0.1,
                   num_train_epochs=phase.epochs,
                   fp16=True,
                   gradient_checkpointing=True,
                   save_steps=1000,
                   eval_strategy="steps",
                   eval_steps=500,
                   logging_steps=50,
                   predict_with_generate=True,
                   generation_max_length=225,
                   dataloader_num_workers=4,
                   seed=42,
                   report_to="tensorboard",
               )

               trainer = Seq2SeqTrainer(
                   model=self.model,
                   args=training_args,
                   train_dataset=train_subset,
                   eval_dataset=self.dataset["validation"],
                   data_collator=WhisperDataCollator(self.processor),
                   compute_metrics=self._compute_metrics,
                   callbacks=[EvalRealTestCallback(...)],
               )
               trainer.train(
                   resume_from_checkpoint=phase.checkpoint if phase != phases[0] else None
               )

               # Evaluate on real test set after each phase
               real_results = self.evaluate_real(phase.name)
               results[phase.name] = real_results

           return results
   ```

### Step 4: Real Test Evaluator (0.5d)
1. Create `src/evaluation/real-test-evaluator.py`:
   ```python
   class RealTestEvaluator:
       def __init__(self, model, processor, test_manifest: Path):
           # test_manifest: JSON with real audio paths + reference transcripts
           self.model = model
           self.processor = processor
           self.test_data = load_test_manifest(test_manifest)

       def evaluate(self) -> EvalResult:
           predictions = []
           references = []
           for sample in self.test_data:
               # Transcribe real audio with fine-tuned model
               audio = load_audio(sample["audio_path"])
               pred = self.transcribe(audio)
               predictions.append(pred)
               references.append(sample["reference_text"])

           # Compute metrics
           wer_score = wer(references, predictions)
           cer_score = cer(references, predictions)

           return EvalResult(
               wer=wer_score, cer=cer_score,
               num_samples=len(predictions),
               predictions=predictions,  # for error analysis
               references=references,
           )
   ```

### Step 5: Entity Evaluator (0.5d)
1. Create `src/evaluation/entity-evaluator.py`:
   ```python
   class EntityEvaluator:
       def evaluate(
           self, predictions: list[str], references: list[str],
           reference_entities: list[list[Entity]]
       ) -> EntityEvalResult:
           # For each sample:
           # 1. Extract entities from prediction (same NER as Phase 2)
           # 2. Match against reference entities
           # 3. Compute per-type precision, recall, F1
           results_by_type = {}
           for entity_type in ["PHONE", "MONEY", "PERSON", "DATE", "ADDRESS"]:
               tp, fp, fn = 0, 0, 0
               for pred, ref_ents in zip(predictions, reference_entities):
                   pred_ents = extract_entities_by_type(pred, entity_type)
                   ref_typed = [e for e in ref_ents if e.type == entity_type]
                   matched = match_entities(pred_ents, ref_typed)
                   tp += len(matched)
                   fp += len(pred_ents) - len(matched)
                   fn += len(ref_typed) - len(matched)
               precision = tp / (tp + fp) if (tp + fp) > 0 else 0
               recall = tp / (tp + fn) if (tp + fn) > 0 else 0
               f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
               results_by_type[entity_type] = {"precision": precision, "recall": recall, "f1": f1}
           
           return EntityEvalResult(per_type=results_by_type, macro_f1=mean_f1(results_by_type))
   ```

### Step 5b: Summary-Aware Evaluator (0.5d)
1. Create `src/evaluation/summary-evaluator.py`:
   - For each test conversation:
     1. ASR transcribes real audio → ASR transcript
     2. LLM summarizes ASR transcript → ASR summary
     3. LLM summarizes ground truth text → reference summary
     4. Compare: ROUGE-L, BERTScore between ASR summary and reference summary
   - This is the TRUE end-to-end metric for call summarization
   - If ROUGE-L >0.85: ASR quality sufficient for summarization despite WER
   - LLM: use same model as production pipeline (GPT-4o-mini or Claude Haiku)

2. Add intent preservation to `src/evaluation/entity-evaluator.py`:
   ```python
   # Intent preservation: classify intent from ASR output, compare with ground truth intent
   def evaluate_intent(self, asr_text: str, reference_intent: str) -> bool:
       # Use keyword matching or lightweight classifier
       asr_intent = classify_intent(asr_text)
       return asr_intent == reference_intent
   ```

3. Add numeric precision config to evaluation:
   ```yaml
   numeric_precision:
     phone_tolerance: 0.0    # exact match
     money_tolerance: 0.05   # ±5%
   ```

### Step 6: Gap Analysis & Error Categorization (0.5d)
1. Create `src/evaluation/gap-analyzer.py`:
   ```python
   class GapAnalyzer:
       def analyze(
           self, synthetic_val_result: EvalResult, real_test_result: EvalResult
       ) -> GapReport:
           gap = real_test_result.wer - synthetic_val_result.wer
           # Categorize the gap:
           # 1. Acoustic gap: errors on noisy real samples that clean synthetic handles fine
           # 2. Speaker gap: errors correlating with unseen speaker characteristics
           # 3. Vocabulary gap: OOV words in real data not in synthetic corpus
           # 4. Style gap: real speech patterns (overlap, interruption) absent in synthetic
           return GapReport(
               wer_gap=gap,
               gap_acceptable=gap < 0.05,
               recommendations=self._recommend(gap, error_categories),
           )
   ```

2. Create `src/evaluation/error-analyzer.py`:
   ```python
   class ErrorAnalyzer:
       def categorize_errors(
           self, predictions: list[str], references: list[str]
       ) -> ErrorReport:
           # For each error:
           # 1. Substitution: tone error? similar consonant? number error?
           # 2. Insertion: hallucination? noise interpreted as speech?
           # 3. Deletion: missed speech? low-energy segment?
           # Group by category, compute frequency
           # Flag top-10 most common error patterns
   ```

### Step 7: Domain Adaptation Recommender (0.25d)
1. Create `src/adaptation/adaptation-recommender.py`:
   ```python
   class AdaptationRecommender:
       def recommend(self, gap_report: GapReport) -> list[Recommendation]:
           recs = []
           if gap_report.wer_gap > 0.05:
               # Analyze error categories to determine cause
               if gap_report.acoustic_errors > 0.4:
                   recs.append(Recommendation(
                       action="retune_augmentation",
                       detail="Real audio noisier than synthetic. Increase heavy aug ratio, lower SNR range.",
                       phases_to_rerun=[4, 5, 6, 7],
                   ))
               if gap_report.vocabulary_errors > 0.3:
                   recs.append(Recommendation(
                       action="expand_corpus",
                       detail="OOV rate too high. Generate more LLM scripts with domain vocabulary.",
                       phases_to_rerun=[2, 3, 4, 5, 6, 7],
                   ))
               if gap_report.speaker_errors > 0.3:
                   recs.append(Recommendation(
                       action="diversify_speakers",
                       detail="Speaker embedding distance high. Clone more diverse speakers; use VoxCPM2 Voice Design to create new speakers from text descriptions for underrepresented dialects.",
                       phases_to_rerun=[3, 4, 5, 6, 7],
                   ))
           return recs
   ```

### Step 8: Semi-Supervised Round 2 (1d)
1. Create `src/adaptation/semi-supervised-loop.py`:
   ```python
   class SemiSupervisedLoop:
       def run_round2(self, fine_tuned_model_path: Path):
           # 1. Load fine-tuned model (Round 1)
           # 2. Re-transcribe ALL real audio (inference only)
           #    - This produces better pseudo-transcripts than vanilla Whisper
           # 3. Compare with Round 1 pseudo-transcripts:
           #    - Where they agree → high confidence, keep
           #    - Where they disagree → use fine-tuned model's version (usually better)
           # 4. Feed improved pseudo-transcripts back to Phase 2
           # 5. Re-run Phases 3-7 with improved text corpus
           # 6. Expected improvement: 1-3% WER per round
           # 7. Diminishing returns: stop after 2-3 rounds
   ```

### Step 9: CLI Entry Points (0.25d)
1. Create `scripts/run-training.py`:
   ```
   python scripts/run-training.py \
     --dataset data/dataset \
     --output data/checkpoints \
     --gpus 0,1 \
     --curriculum  # enable 3-phase curriculum
   ```
2. Create `scripts/run-evaluation.py`:
   ```
   python scripts/run-evaluation.py \
     --model data/checkpoints/hard/best \
     --test-manifest data/real_test/manifest.json \
     --output data/eval_results
   ```
3. Create `scripts/run-adaptation.py`:
   ```
   python scripts/run-adaptation.py \
     --eval-results data/eval_results \
     --action recommend  # or "retranscribe" for Round 2
   ```

## Todo List

- [ ] 7.1 Implement lora-config.py
- [ ] 7.2 Implement whisper-data-collator.py
- [ ] 7.3 Implement curriculum-trainer.py with 3-phase schedule
- [ ] 7.4 Implement training-callbacks.py (eval triggers, logging)
- [ ] 7.5 Implement real-test-evaluator.py
- [ ] 7.6 Implement entity-evaluator.py with per-type F1 + intent preservation
- [ ] 7.6b Implement summary-evaluator.py with ROUGE-L + BERTScore
- [ ] 7.7 Implement gap-analyzer.py
- [ ] 7.8 Implement error-analyzer.py
- [ ] 7.9 Implement adaptation-recommender.py
- [ ] 7.10 Implement semi-supervised-loop.py for Round 2
- [ ] 7.11 Create CLI scripts (train, eval, adaptation)
- [ ] 7.12 Run curriculum training (3 phases)
- [ ] 7.13 Evaluate on real test set — record WER, CER, Entity F1
- [ ] 7.14 Gap analysis — decide if domain adaptation needed
- [ ] 7.15 If gap >5%: run adaptation recommendations, retrain
- [ ] 7.16 Semi-supervised Round 2 if time permits

## Success Criteria

### Primary (must achieve)
- Training completes without OOM or crashes on 2 GPUs
- Real test WER <15% (baseline PhoWhisper-large is ~4.67% on VIVOS, ~13.75% on VLSP-T1 — already Vietnamese-optimized; expect some regression from synthetic-only training)
- Entity F1 >0.80 (macro average across entity types)
- PHONE entity F1 >0.90 (most structured, should be highest)
- MONEY entity F1 >0.85
- Summary ROUGE-L >0.80 on real test set (summary from ASR output vs summary from ground truth)
- Intent preservation accuracy >90% on real test set

### Stretch (aim for)
- Real test WER <5% (match or beat PhoWhisper baseline on call center domain — would indicate excellent synthetic data)
- Synthetic→real WER gap <3%
- Entity F1 >0.90 macro
- Round 2 improves WER by ≥1%

### Honest Expectations
| Metric | Baseline (PhoWhisper-large) | Expected (synthetic fine-tune) | Optimistic |
|--------|---------------------------|-------------------------------|------------|
| WER (real test) | ~5-14% (domain-dependent) | 4-10% | <4% |
| CER (real test) | ~3-8% | 3-6% | <3% |
| Entity F1 (macro) | ~0.80 | 0.85-0.92 | >0.95 |
| PHONE F1 | ~0.85 | 0.90-0.96 | >0.97 |
| Summary ROUGE-L | ~0.80 | 0.85-0.92 | >0.93 |
| Intent Accuracy | ~0.70 | 0.85-0.92 | >0.95 |

Note: Fine-tuning CAN improve over baseline even with synthetic data because:
1. Domain adaptation (call center vocabulary, patterns)
2. Entity-rich training data focuses the model on what matters
3. Vietnamese-specific corrections via curriculum hard samples
4. Curriculum learning forces exposure to hard acoustic conditions
5. PhoWhisper already has strong Vietnamese phonetic knowledge — synthetic fine-tuning adds call center domain vocabulary and patterns

But it CAN also regress if:
1. Synthetic→real acoustic gap is too large
2. TTS artifacts create shortcuts the model learns instead of real phonetics
3. Corpus diversity insufficient

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| WER regression vs baseline | MEDIUM | HIGH | Compare after each curriculum phase; stop early if regressing |
| OOM during training | LOW | MEDIUM | Gradient checkpointing + LoRA keeps VRAM ~12GB; reduce batch if needed |
| Curriculum doesn't help (flat performance) | MEDIUM | LOW | Compare curriculum vs no-curriculum ablation; fall back to standard training |
| Entity F1 low despite good WER | MEDIUM | HIGH | Entity-weighted evaluation; investigate if TTS garbles entities specifically |
| Semi-supervised Round 2 doesn't improve | MEDIUM | LOW | Expected — diminishing returns; stop after 2 rounds max |
| Fine-tuned model overfits to TTS artifacts | MEDIUM | HIGH | Monitor real-test WER during training; early stopping on real-test metric |

## Security Considerations
- Real test set never enters training pipeline (enforce via directory isolation)
- Model checkpoints stored locally, not uploaded until validated
- Training logs may contain sample text — ensure no real PII in synthetic corpus

## Next Steps
- After Phase 7: model ready for integration into ASR→LLM summarization pipeline
- If results satisfactory: merge LoRA weights, export to production format (CTranslate2/ONNX)
- If gap too large: iterate Phases 2-7 with domain adaptation recommendations
- Long-term: as more real audio becomes available for training, transition to real-data fine-tuning
