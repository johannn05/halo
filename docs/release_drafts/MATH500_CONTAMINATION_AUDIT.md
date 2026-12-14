# Publishable Public `MATH-500` Five-Level Contamination Audit

> **Machine-Readable Artifact:** `logs/math500_public_contamination_audit.json`  
> **Audit Script:** `scripts/edgethink/audit_public_math500_contamination.py`  
> **Public Reference:** `HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` (`test.jsonl`, `500` prompts; verified SHA-256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`)  
> **Isolation Guarantee:** This audit reads ONLY public `MATH-500` `problem` text (`gold_answers_accessed: false`, `private_sealed_files_accessed: false`). Zero gold answers, zero sealed benchmark identifiers, zero protected matched pairs, and zero item-level correctness records are included.

---

## 1. Audited Splits, Reference Coverage & Matching Methodology

Each dataset split used in `H3-QAT-4`'s training, activation calibration, and held-out loss monitoring was audited **separately** against all `500` public `MATH-500` prompts:

- **Full training set (`shortest_natural_sft/train`):** `4,612` rows (`1,419` math, `1,432` tool_calling, `951` instruction_following, `810` general_qa).
- **Activation calibration set (`activation_calibration_172`):** `172` rows (`40` math, `51` instruction_following, `44` tool_calling, `37` general_qa; Wave C PTQ fixed-affine grid calibration, `0` gradient steps).
- **Held-out validation/test split (`shortest_natural_sft/test`):** `137` rows (`53` math, `39` tool_calling, `35` instruction_following, `10` general_qa; `0` gradient steps, `0` calibration use).

### Prompt Representations Audited
To prevent short prompts from evading similarity thresholds due to appended answer-formatting instructions, **both** representations were indexed and matched for every audited row:
1. **Wrapped training representation:** Exact `user` message text stored in `messages` (including the appended `Put your final answer in \boxed{}.` instruction).
2. **Raw source prompt:** User prompt stripped of appended EdgeThink answer-format wrappers (`strip_prompt_wrapper`).

### Five-Level Matching Hierarchy & Thresholds (Consistent with `data/dedup.py` & `wave_g_sealed_check.py`)
1. **`exact`:** Exact raw string equality between candidate prompt and public reference prompt.
2. **`normalized`:** Exact equality after lowercasing, stripping math delimiters (`$`, `\(`, `\)`, `\[`, `\]`, `\left`, `\right`), collapsing whitespace, and trimming outer punctuation (`normalize_prompt_text`).
3. **`fuzzy_13gram`:** At least `1` shared normalized 13-word n-gram (short prompts `< 13` words emit a single full-word gram).
4. **`near_duplicate`:** Normalized 5-word shingle matching (`shingle_words = 5`) with either Jaccard similarity `>= 0.50` OR containment `>= 0.70` when the shorter text has at least `4` shingles (`min_shingles_for_containment = 4`).
5. **`structural`:** Exact equality of number-masked structural skeletons (`wave_g_pool.skeleton`) restricted to templates with `>= 4` numeric literals (`min_numbers = 4`) and `>= 8` tokens (`min_tokens = 8`).

---

## 2. Aggregate Overlap Counts by Split & Matching Level

| Audited Split | Role / Exposure | Rows Audited (Math / Non-Math) | `exact` | `normalized` | `fuzzy_13gram` | `near_duplicate` | `structural` | Total Flagged (Combined) | Raw-Only Rescued |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`shortest_natural_sft/train`** | **Actual gradient training (`conv_w4_23` + `h3_qat_23`)** | **`4,612`** (`1,419` / `3,193`) | `0` | `0` | `0` | **`0`** | `0` | **`0`** | `0` |
| **`activation_calibration_172`** | **Wave C PTQ activation calibration (`0` gradient steps)** | **`172`** (`40` / `132`) | `0` | `0` | `0` | **`0`** | `0` | **`0`** | `0` |
| **`shortest_natural_sft/test`** | **Held-out validation/test split (`0` gradient, `0` calibration)** | **`137`** (`53` / `84`) | `0` | `0` | `0` | **`1`** | `0` | **`1`** | `0` |

*Both wrapped-prompt and raw-prompt scans produced identical aggregate overlap counts across all three splits (`0/4,612` train, `0/172` calibration, `1/137` held-out test).*

---

## 3. Interpretation of the Single Flagged Case & Historical Provenance

### A. Single Public `MATH-500` Flag (`train_math/35022/s0`) — Held-Out Test Split ONLY
- **Origin:** `shortest_natural_sft/test` (`137`-row held-out validation/test split).
- **Critical Provenance Fact:** This flag originated **exclusively in the `137`-row held-out validation/test split**, **NOT** in the `4,612`-row gradient training set (`0/4,612` flags) and **NOT** in the `172`-row activation calibration set (`0/172` flags; all historical calibration rows passed their checks). It had **zero optimizer/gradient exposure** and **zero activation-calibration exposure**.
- **Automated Match Statistics:** Strongest level `near_duplicate` (`1` matched public prompt); raw source prompt `jaccard = 0.8000`, `containment = 0.8889`; wrapped prompt `jaccard = 0.5000`, `containment = 0.8889`. (Evaluating raw prompts raised Jaccard from `0.5000` at the threshold boundary to `0.8000`, confirming the importance of stripping appended wrappers during contamination auditing.)
- **Cross-Reference to Historical Owner Adjudication (`logs/historical_audit/owner_adjudication_sanitized.json`):** In the owner-only historical adjudication (`2026-12-09`, SHA-256 `2d2ae878...`), this exact held-out test item (`sft_test::train_math/35022/s0`) was manually adjudicated as **`template_similarity`** (`same_answer_or_isomorphic: "no"`, `0` genuine duplicates). Exact leave-one-out sensitivity bounds further confirmed that one row in the `137`-row held-out loss split cannot flip any continuation gate.

### B. Separately Preserved Historical `dev_math` Flag (`sft20a/train_math_v4/38597/g1`)
- Distinct from `MATH-500`, the historical owner-only audit against development suite `dev_math` (`150` rows) flagged `sft20a/train_math_v4/38597/g1` in `shortest_natural_sft/train` (`max_jaccard = 0.5000`, `max_containment = 0.6667`, raw prompt match) and its identical copy in experimental control `g0_training_rows_v4.jsonl`.
- **Traced Training Exposure:** Because `sft20a/train_math_v4/38597/g1` lies in `shortest_natural_sft/train`, it was exposed to gradient updates during Stage-1 W4 training (`conv_w4_23`) and Stage-2 Wave D QAT (`h3_qat_23`).
- **Owner Adjudication:** Independently adjudicated by the owner as **`template_similarity`** (`same_answer_or_isomorphic: "no"`, `0` genuine duplicates; `dev_math` is a development retention suite whose adaptive selection bias is already disclosed, not a sealed test benchmark).

---

## 4. Explicit Five-Way Methodological Distinction

To maintain strict scientific transparency, we explicitly separate five concepts that are often conflated:

1. **New Public `MATH-500` Audit (`logs/math500_public_contamination_audit.json`):** Reproducible, publicly verifiable 5-level scan against `HuggingFaceH4/MATH-500@6e4ed1a2` prompts only (`0/4,612` train, `0/172` calibration, `1/137` held-out test).
2. **Historical Owner-Only Sealed Adjudication (`logs/historical_audit/owner_adjudication_sanitized.json`):** Prior owner-executed 25-run scan across sealed `MATH-500`, `AIME 2024–2026`, and `dev_math`, plus manual adjudication of all `3` automated near-duplicate flags (`2` unique pairs) as `template_similarity` (`0` genuine duplicates).
3. **Actual Gradient-Training Exposure:** Only the `4,612` rows of `shortest_natural_sft/train` ever entered optimizer updates; this set shows **`0/4,612` `MATH-500` flags** across all five levels (and `1` owner-adjudicated `template_similarity` flag against development `dev_math`).
4. **Validation / Checkpoint-Selection Exposure:** The `137`-row held-out test split monitored SFT/QAT held-out cross-entropy loss (`0` gradient steps, `0` calibration use) and contains the single `MATH-500` `template_similarity` flag (`train_math/35022/s0`).
5. **Template Similarity vs. Confirmed Duplicate Contamination:** Shared algebraic/word-problem phrasing (`5`-word shingle overlap) with different parameters and non-isomorphic answers (`template_similarity`) is distinguished from exact, normalized, or isomorphic problem duplication (`0` confirmed duplicates).

---

## 5. Non-Overclaiming Scope Boundary

This audit quantifies overlap strictly between the three specified EdgeThink splits (`4,612` train, `172` calibration, `137` held-out test) and public `HuggingFaceH4/MATH-500@6e4ed1a2` prompts under the five documented string/shingle/structural matching rules. **We do NOT claim universal absence of contamination**, absence of deep semantic paraphrases below these thresholds, or absence of upstream pretraining exposure in the base model `google/gemma-4-E4B-it@4ecc2ba6`.
