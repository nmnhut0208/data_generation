# Phase 2: Text Corpus Preparation

## Context Links
- [Plan Overview](plan.md)
- [Phase 1](phase-01-project-setup-and-real-audio-analysis.md) — provides pseudo-transcripts

## Overview
- **Priority**: P1
- **Status**: Pending
- **Effort**: 3d
- **Depends on**: Phase 1 (pseudo-transcripts)

Build a rich, entity-annotated Vietnamese call center conversation corpus from two sources: cleaned pseudo-transcripts (real audio inference) and LLM-generated scripts. This text corpus is the ground truth for all synthetic audio — its quality directly determines training data quality.

## Key Insights
- Ground truth text quality is THE most important factor — TTS garbage-in = garbage-out
- Entity density matters for summarization: names, phone numbers, money amounts, dates, addresses
- Vietnamese disfluencies ("ừ", "à", "dạ", "vâng") are critical for realistic ASR training
- Code-switching (Vietnamese + English product names, technical terms) is common in call centers
- Multi-turn conversation structure must be preserved (agent/customer roles)

## Requirements

### Functional
- Clean and validate pseudo-transcripts from Phase 1
- Generate 500+ unique conversation scripts via LLM API
- Entity annotation (NER) on all text: PERSON, PHONE, MONEY, DATE, ADDRESS, PRODUCT, ORG
- Conversation format: multi-turn with speaker roles (agent/customer)
- Include natural disfluencies and code-switching patterns
- Diversity analysis: vocabulary coverage, entity distribution, scenario distribution
- Conversation Completeness validation: every conversation must have opening + problem_statement + resolution_or_next_step
- Customer intent classification per conversation: INQUIRY, COMPLAINT, ORDER, SUPPORT, CANCELLATION, PAYMENT, OTHER (stored as `intent` field in conversation metadata)
- Include dialect-specific expressions tagged per conversation (`target_dialect`) for TTS voice selection:
  - Bắc: "thế à", "nhỉ", "ừ nhỉ", "có phải không"
  - Nam: "vậy á", "hen", "nghen", "dzậy", "nè"
  - Trung: "răng", "mô", "ni", "rứa"

### Non-functional
- LLM generation cost: <$50 total (batch API pricing)
- Entity annotation: >95% recall on known entity types
- Text corpus: 50,000+ utterances minimum (combining real + generated)

## Architecture

### Data Flow
```
pseudo_transcripts/*.json (Phase 1)
  ├─→ [text cleaner]     ─→ cleaned_transcripts/
  └─→ [entity extractor] ─→ annotated_transcripts/

LLM API (GPT-4o / Claude)
  ├─→ [script generator]  ─→ generated_scripts/
  └─→ [entity extractor]  ─→ annotated_scripts/

Both ─→ [corpus merger] ─→ corpus/
  ├── conversations.jsonl    (all conversations)
  ├── entity_stats.json      (distribution analysis)
  └── diversity_report.json  (vocabulary, scenarios)
```

### File Structure
```
src/
├── corpus/
│   ├── text-cleaner.py               # Clean pseudo-transcripts
│   ├── llm-script-generator.py       # Generate conversations via LLM
│   ├── entity-annotator.py           # NER extraction
│   ├── corpus-merger.py              # Combine sources + dedup
│   └── diversity-analyzer.py         # Vocabulary/entity/scenario stats
scripts/
└── run-corpus-preparation.py         # CLI entry point
data/
└── corpus/
    ├── conversations.jsonl
    ├── entity_stats.json
    └── diversity_report.json
```

## Implementation Steps

### Step 1: Text Cleaning Pipeline (0.5d)
1. Create `src/corpus/text-cleaner.py`:
   ```python
   def clean_transcript(raw: dict) -> CleanedTranscript:
       # 1. Remove Whisper hallucination patterns:
       #    - Repeated phrases (>3 consecutive repeats)
       #    - Known hallucination strings ("Cảm ơn đã xem", "Subscribe", etc.)
       #    - Segments with no_speech_prob > 0.6
       # 2. Normalize Vietnamese text:
       #    - Unicode NFC normalization
       #    - Fix common Whisper Vietnamese errors (tone mark placement)
       #    - Normalize numbers to spoken form AND digit form (keep both)
       # 3. Segment into utterances by speaker turn (from diarization)
       # 4. Filter: min 3 words per utterance, max 200 words
       # 5. Tag: source="real_pseudo_transcript"
   ```
2. Output format per conversation:
   ```json
   {
     "conversation_id": "conv_001",
     "source": "real_pseudo_transcript",
     "turns": [
       {"speaker": "agent", "text": "Xin chào, em là Lan từ công ty ABC ạ.", "start": 0.0, "end": 2.5},
       {"speaker": "customer", "text": "Dạ chào em, anh muốn hỏi về gói cước tháng.", "start": 2.8, "end": 5.1}
     ]
   }
   ```

### Step 2: LLM Script Generation (1.5d)
1. Create `src/corpus/llm-script-generator.py`:
   - Define scenario templates (10+ categories):
     ```python
     SCENARIOS = [
         "pricing_inquiry",      # Hỏi giá, gói cước
         "complaint",            # Khiếu nại dịch vụ
         "order_placement",      # Đặt hàng
         "technical_support",    # Hỗ trợ kỹ thuật
         "account_inquiry",      # Tra cứu tài khoản
         "payment_issue",        # Vấn đề thanh toán
         "cancellation",         # Hủy dịch vụ
         "appointment_booking",  # Đặt lịch hẹn
         "product_info",         # Thông tin sản phẩm
         "general_inquiry",      # Hỏi chung
         "escalation",           # Chuyển cấp xử lý
     ]
     ```
   - LLM prompt template (per scenario):
     ```
     Generate a realistic Vietnamese call center conversation between an agent and a customer.
     
     Scenario: {scenario}
     Requirements:
     - 8-20 turns per conversation
     - Agent speaks formal Vietnamese, customer varies (formal to casual)
     - Include specific entities: at least 2 of [person name, phone number, money amount, date, address]
     - Include natural Vietnamese filler words: ừ, à, dạ, vâng, ạ, nhé
     - Include occasional English words for products/brands (e.g., "iPhone", "Premium", "WiFi")
     - Include hesitations, self-corrections ("à không, ý em là...")
     - Money amounts in Vietnamese format (e.g., "hai trăm năm mươi nghìn", "250k")
     - Phone numbers spoken naturally (e.g., "không chín tám, ba hai một, bốn năm sáu bảy")
     - Include dialect-specific expressions where natural (Bắc/Nam/Trung, see target_dialect tag)
     - Tag conversation with target_dialect for TTS voice selection
     
     Output as JSON array of turns with "speaker" and "text" fields, plus top-level "intent" and "target_dialect".
     ```
   - Batch generation: 50 conversations per scenario × 10 scenarios = 500 base
   - Variation: regenerate 20% with different entity values → 600 total
   - Use async API calls, rate-limited, with retry logic

2. Post-process LLM outputs:
   - Validate JSON structure
   - Check minimum turn count (≥8)
   - Check entity presence (≥2 entity types per conversation)
   - Reject and regenerate failures
   - Tag: `source="llm_generated"`

### Step 3: Entity Annotation + Intent Classification (0.5d)
1. Create `src/corpus/entity-annotator.py`:
   - Use underthesea (Vietnamese NLP) for base NER
   - Also classify customer intent per conversation: INQUIRY, COMPLAINT, ORDER, SUPPORT, CANCELLATION, PAYMENT, OTHER — store as `intent` field in conversation metadata
   - Regex patterns for structured entities:
     ```python
     ENTITY_PATTERNS = {
         "PHONE": r"(\d{3,4}[\s.-]?\d{3,4}[\s.-]?\d{3,4})",
         "MONEY": r"(\d+[\.,]?\d*\s*(nghìn|ngàn|triệu|tỷ|đồng|VND|k|tr))",
         "DATE": r"(\d{1,2}[/-]\d{1,2}[/-]?\d{0,4}|ngày\s+\d{1,2}\s+tháng\s+\d{1,2})",
         "TIME": r"(\d{1,2}\s*(giờ|h)\s*\d{0,2}\s*(phút|p)?)",
     }
     ```
   - LLM-assisted annotation for ambiguous entities (batch, low cost)
   - Output: inline entity tags in text + separate entity list per conversation
   ```json
   {
     "text": "Dạ số điện thoại của anh là 098 321 4567",
     "entities": [{"type": "PHONE", "value": "098 321 4567", "start": 28, "end": 40}]
   }
   ```

### Step 4: Corpus Merging & Deduplication (0.25d)
1. Create `src/corpus/corpus-merger.py`:
   - Combine real pseudo-transcripts + LLM-generated scripts
   - Deduplicate by text similarity (TF-IDF cosine, threshold 0.9)
   - Assign unique conversation IDs
   - Balance: ensure no single scenario >20% of corpus
   - Output: `data/corpus/conversations.jsonl`

### Step 5: Diversity Analysis (0.25d)
1. Create `src/corpus/diversity-analyzer.py`:
   - Vocabulary size and coverage (vs Vietnamese frequency list)
   - Entity type distribution (target: balanced across types)
   - Scenario distribution
   - Utterance length distribution (words per turn)
   - Code-switching frequency
   - Output: `data/corpus/diversity_report.json`
   - Flag gaps: "Need more MONEY entities", "Missing long conversations (>15 turns)"

### Step 6: Conversation Completeness Validation (0.25d)
1. Create `src/corpus/conversation-completeness-checker.py`:
   - Check each conversation has 3 required parts:
     1. Opening: greeting/identification (first 1-3 turns)
     2. Problem statement: customer explains issue (turns 2-5)
     3. Resolution OR next-step: agent provides solution/escalation (last 2-4 turns)
   - Use keyword matching + LLM classification (batch, low cost):
     - Opening keywords: "xin chào", "alo", "em là", "tổng đài"
     - Problem keywords: "muốn hỏi", "bị lỗi", "khiếu nại", "cần"
     - Resolution keywords: "đã xử lý", "sẽ", "em ghi nhận", "xin cảm ơn"
   - Reject conversations missing any part → regenerate with LLM
   - Tag each conversation: `completeness_score` (0-3)

## Todo List

- [ ] 2.1 Implement text-cleaner.py for pseudo-transcript cleaning
- [ ] 2.2 Define scenario templates and LLM prompt templates
- [ ] 2.3 Implement llm-script-generator.py with async batch generation
- [ ] 2.4 Implement entity-annotator.py (underthesea + regex + LLM)
- [ ] 2.5 Implement corpus-merger.py with deduplication
- [ ] 2.6 Implement diversity-analyzer.py
- [ ] 2.7 Create run-corpus-preparation.py CLI
- [ ] 2.8 Generate 500+ conversations and validate quality
- [ ] 2.9 Review entity distribution, fill gaps if needed
- [ ] 2.10 Final corpus stats: utterance count, entity count, scenario balance
- [ ] 2.11 Implement conversation-completeness-checker.py
- [ ] 2.12 Validate intent classification coverage across all conversations

## Success Criteria
- Corpus contains 50,000+ utterances across 1000+ conversations
- Every conversation has ≥2 entity types annotated
- Scenario distribution: no category >20%, no category <5%
- Entity annotation recall >95% (spot-check 50 conversations manually)
- Code-switching present in >30% of conversations
- Vietnamese disfluencies present in >80% of conversations
- Conversation completeness: >95% conversations have all 3 parts (opening + problem + resolution)
- Intent field present on all conversations, distribution across ≥5 intent categories

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| LLM generates unnatural Vietnamese | Include real pseudo-transcripts as few-shot examples in prompt |
| Entity annotation misses spoken-form numbers | Dual regex: digit form + Vietnamese spoken form patterns |
| Pseudo-transcripts too noisy | Aggressive cleaning + only use segments with high Whisper confidence |
| LLM API rate limits | Async with exponential backoff; cache all responses |
| Corpus too homogeneous | Diversity analyzer flags gaps early; targeted generation to fill |

## Security Considerations
- LLM API keys in `.env`, never committed
- Generated conversations must not contain real customer PII from pseudo-transcripts
- Strip any accidental real names/numbers from pseudo-transcripts before merging

## Next Steps
- Phase 3 uses `conversations.jsonl` as input text for TTS generation
- Entity annotations used in Phase 5 for entity-specific round-trip filtering
