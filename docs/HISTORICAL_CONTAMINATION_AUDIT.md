# Historical Contamination Exposure & Checker Integrity Audit

**Date:** 2026-12-09  
**Scope:** Complete training, replay, calibration, and completion-generator lineage of Flagship `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`, packed SHA-256 `83f8829e...`, master `c109dac1...bc34`), failed `G1 v4`, superseded `G0 v4`, and cleared `G0 v5`.  
**Governance:** `$0` cloud spend; zero agent access to `reference/`; zero execution of owner-only sealed checks; zero modifications to frozen datasets, checkpoints, or matching thresholds; zero edits to `configs/edgethink/wave_g_g0_curated.yaml` in this audit workstream; `final_review: false`.

---

## 1. Executive Summary: Defect, Completed 5-Level Audit & Owner Adjudication

- **Completed owner-only 5-level audit + manual adjudication (`2026-12-09`):** All `25` owner-executed 5-level runs (`h3_sft_train_4612`, `h3_cal172_and_test137`, `g1_v4_1200`, `g0_v4_1200`, and `g0_v5_1200` × 5 corpora: `MATH-500`, `AIME 2024–2026`, isolated `dev_math`) completed with all 11 bundle/reference SHA-256 pins verified and full candidate/reference coverage:
  - **Zero `exact`, `normalized`, `fuzzy_13gram`, or `structural` overlaps** across all `25` runs.
  - **Original automated `near_duplicate` flags preserved (`3` flags across `2` unique candidate–corpus pairs):**
    1. `h3_sft_train` (`4,612` rows) vs `dev_math`: **REVIEW** (`1` `near_duplicate`, `sft20a/train_math_v4/38597/g1`, `logs/historical_audit/sealed_h3_sft_train_dev_math.json`, SHA-256 `3b9a8bb5...`). All 4 sealed checks (`MATH-500`, `AIME 2024–2026`) **PASS** (`0` exclusions).
    2. `h3_cal_test` (`309` rows = `172` calibration + `137` held-out test) vs `MATH-500`: **REVIEW** (`1` `near_duplicate`, `sft_test::train_math/35022/s0`, `logs/historical_audit/sealed_h3_cal_test_math500.json`, SHA-256 `1dfd3733...`). Originated **100% from the `137` held-out test rows (`0/172` in Wave C activation calibration)**; other 4 checks **PASS**.
    3. `g0_v4` (`1,200` rows) vs `dev_math`: **FAIL** (`1` `near_duplicate`, byte-for-byte identical row `sft20a/train_math_v4/38597/g1` hitting the exact same `dev_math` reference record, `logs/wave_g_curated/sealed_g0_v4_dev_math.json`, SHA-256 `7b8da667...`). All 4 sealed checks **PASS**.
  - **`G1 v4` (`1,200` rows) & `G0 v5` (`1,200` rows):** Both **PASS all 5/5 automated checks (`0` exclusions)**.
  - **Owner manual adjudication (`2026-12-09T05:52:24Z`, `logs/historical_audit/owner_adjudication_sanitized.json`, SHA-256 `2d2ae878102162462e29e98b5b5a285e8bbf1c0dca47717837ca105a6663bb22`):** All 11 SHA-256 pins verified; **all 3 flagged cases classified as `template_similarity` with `same_answer_or_isomorphic: no`** (`0` `genuine_duplication`, `0` `materially_equivalent`, `0` `unresolved`).
- **Confirmed implementation defect (repaired on `origin/work` at `be8b72e9`):** Prior to integrating `g0_contamination_check_repair.patch` (SHA-256 `5cebfec58520142d72224f22f6b516ca5293e8f7c94ebedba521b8d10af4f9a8`), `scripts/edgethink/wave_g_candidates.py::_verify_hash` silently ignored `--source-texts` for hashless `messages`-schema candidate rows, causing short wrapped math prompts (`< 13` normalized words + `\n\nPut your final answer in \boxed{}.`) to miss exact raw-prompt matches (`67/543` missed self-matches on `G0 v4`). All subsequent 25 historical + `G0 v4`/`v5` checks ran with the repaired checker and verified `--source-texts` bundles (`absent_with_source` = 100% of candidates).
- **Historical impact & disposition (Sections 6–10):**
  1. **Flagship `H3-QAT-4` (`shortest_natural_sft` train `4,612`, Wave C calibration `172`, held-out test `137`):** **CLEARED** of genuine duplication and material equivalence across all 5 evaluation corpora (`MATH-500`, `AIME 2024–2026`, `dev_math`). Zero retraining, zero recalibration, and zero checkpoint weight modifications required; original automated flags and manual adjudication evidence are preserved verbatim.
  2. **`G1 v4` (`1,200` rows; already `NOT QUALIFIED` at step 75, NOT flagship):** **CLEARED** on full raw-prompt 5-level re-verification (`5/5` PASS, `0` exclusions across `1,985` indexed candidate texts), superseding the earlier wrapped-only `sealed_g1_training_rows_v4.json` gap while preserving the original file.
  3. **`G0 v4` -> `G0 v5` (`1,200` rows):** `G0 v4` (`dev_math` FAIL, later adjudicated `template_similarity`) is preserved unmodified and superseded by minimal deterministic replacement `G0 v5` (`dataset_sha256: 9736b246...`), which **PASSED all 5/5 automated contamination checks (`0` exclusions)**; G0 launch configuration is managed separately by the main agent under owner authorization.
- **Release Gate:** The historical contamination audit gate for Flagship `H3-QAT-4` is **CLEARED** with full automated and manual audit trails. `final_review` remains `false` pending explicit owner decision and remaining pre-submission checks.

---

## 2. Stage-by-Stage Lineage Audit (`H3-QAT-4`, Upstream, Replay, Calibration, `G1 v4`, `G0 v4`)

Flagship `H3-QAT-4` initializes its weights directly from **Stock BF16** (`google/gemma-4-E4B-it@4ecc2ba6`) -> `conv_w4_23` (`350` steps) -> Wave C `H3-Affine-4` (activation-weighted PTQ calibration) -> Wave D `H3-QAT-4` (`250` steps). It does **not** inherit Pilot B1 / Arm B weights (`scripts/edgethink/conventional_w4_23.py`), though Pilot B1 (`step 600`) generated the raw math *completions* in `groups.jsonl` later filtered into `shortest_natural_sft`.

| Stage & Role | Exact Frozen Dataset & SHA-256 | Source Provenance & Composition | Checker & Text Form Used | Original Clearance Status | Remaining Coverage Gap / Defect |
|---|---|---|---|---|---|
| **0A. `train_math` split** (Direct upstream math prompts) | `manifests/dataset_splits_sha256.json` (`train_math`: `2,500` rows) | DeepScaleR (`agentica-org/DeepScaleR-Preview-Dataset`) | `data.dedup.deduplicate_against_sealed` (**3-level**: `exact`, `normalized`, `fuzzy_13gram`) on **raw unwrapped `problem`** vs `MATH-500` (500), `AIME 24–26` (90), `dev_math` (150) | **Valid for 3 levels** (`0` surviving overlaps; NOT affected by `wave_g_candidates` bug) | Never scanned under Wave G's 2 stricter levels (`near_duplicate`, `structural`). All `518` used rows are audited in Bundle 1 (`h3_sft_train_4612`) and `53`+`11` in Bundle 2. |
| **0B. `train_math_v4` split** (Direct upstream math prompts) | `artifacts/training_sources/fresh_math_v4.jsonl` (`b9c110dc41c8abf614d7d61e796e8bdadce4db071d257d88672e01756396e010`, `4,200` rows) | Fresh DeepScaleR problems disjoint from `train_math` & `dev_math` | `data.dedup.deduplicate_against_sealed` (**3-level**) on **raw unwrapped `problem`** vs `MATH-500`, `AIME 24–26`, `dev_math` | **Valid for 3 levels** (`0` surviving overlaps; NOT affected by `wave_g_candidates` bug) | Never scanned under `near_duplicate` + `structural`. All `901` used rows are audited in Bundle 1 and `29` in Bundle 2. |
| **1A. Non-math pools & `mix_75_25_v4`** (Direct replay + calibration source) | `artifacts/training_mix/mix_75_25_v4/mix.jsonl` (`bd184fc4916596444ca230f7e1475eab7a13b12d0601c12a5e274029dc205382`, `16,424` rows) | `5,395` wrapped math (`train_math`+`v4`), `5,452` Hermes tool-calling, `3,973` Tulu-3 IF, `1,604` UltraChat QA | `token_balanced_mix.py::remove_eval_overlap` (**3-level `data.dedup`**) against all 6 eval suites (`MATH-500`, `AIME 24–26`, `dev_math`, `IFEval`, `MMLU-Pro`, `BFCL`) | **Valid for 3 levels on non-math** (`0` surviving overlaps). *Subtle note:* math rows were checked wrapped here, relying on Stage 0A/0B raw-prompt clearance. | Never scanned under `near_duplicate` + `structural`. All `3,193` non-math rows entering `H3-QAT-4` + `132` Wave C non-math rows are audited in Bundles 1–2. |
| **1B. `mix_55_22_13_10_correct` / Pilot B1 step 600** (Indirect completion generator ONLY; weights NOT inherited) | `artifacts/training_mix/mix_55_22_13_10_correct/mix.jsonl` (`2ab9cb959b12262e16dd814656540160f52e8787b0cd5a5d2e5cba537ec61b0a`, `7,785` rows) -> `groups.jsonl` (`6b8b6eaf...`) | Subset of `mix_75_25_v4` + correct math rollouts; trained Pilot B1 step 600 which sampled `groups.jsonl` math responses | Inherited Stage 0/1A 3-level `data.dedup` + secondary substring check (`912` rows logged `too_short_to_check`) | **Indirect lineage only** (no Pilot B1 weights inherited by `H3-QAT-4`; prompts in `groups.jsonl` came from `train_math`/`train_math_v4`) | Documented transparently as upstream completion-generator lineage; never checked at `near_duplicate`/`structural`. |
| **2 & 4. `conv_w4_23` (350 steps) & Flagship `H3-QAT-4` (250 steps)** (DIRECT optimizer exposure!) | `artifacts/sft_efficiency_20a/shortest_natural_sft/dataset`: `train/data-00000-of-00001.arrow` (`fe06004729a240c6b9405cd1f1851dd5ee061cccc04c14dc69e001402225eb71`, `4,612` rows); `test/data-00000-of-00001.arrow` (`45e77b201d451f79f4585741acd43ec9cb73fffbdd4b6cc906ab85fa71828cab`, `137` rows) | **Train (`4,612`):** `1,419` math (`518` `train_math` + `901` `train_math_v4`, all wrapped, `148` raw prompts `< 13` words; `0` in `dev_math`) + `3,193` non-math (`1,432` tool, `951` IF, `810` QA; `100%` from `mix_75_25_v4`). **Test (`137`):** `53` `train_math` (`3` `< 13` words) + `84` non-math. | Inherited Stage 0/1A **3-level `data.dedup`** ONLY. Never run through 5-level `wave_g_sealed_check.py`. | **Incomplete against Wave G 5-level standard** (3-level raw math clearance valid, **but `near_duplicate` & `structural` NEVER run on the full `4,612` train + `137` test rows**) | **MANDATORY PRE-RELEASE OWNER CHECK:** Run Bundle 1 (`h3_sft_train_4612`, `6,069` texts incl. `1,419/1,419` raw unwrapped prompts from `groups.jsonl`) + Bundle 2 (`h3_cal172_and_test137`). |
| **3. Wave C `H3-Affine-4` Activation Calibration** (Direct PTQ grid calibration for `H3-QAT-4`'s frozen W3 grid) | `artifacts/act_calibration/rows/calibration_rows.jsonl` (`0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5`, `172` rows) | `40` math (`11` `train_math` + `29` `train_math_v4`, all wrapped) + `37` QA + `51` IF + `44` tool (`172/172` traced to `mix_75_25_v4`) | Inherited Stage 0/1A **3-level `data.dedup`** ONLY | **Incomplete against Wave G 5-level standard** (activation moments only, no gradient updates, but `near_duplicate` + `structural` never run) | **MANDATORY PRE-RELEASE OWNER CHECK:** Covered completely in Bundle 2 (`h3_cal172_and_test137`, `309` candidates, `402` candidate texts). |
| **5. `G1 v4`** (Failed step-75 arm; NOT flagship; preserved negative result) | `artifacts/wave_g_curated/g1_training_rows_v4.jsonl` (`df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6`, `1,200` rows); `id_text_map_v4.jsonl` (`00256548...`) | `543` new (`220` OpenR1 math [`25` `< 13` words], `242` Nemotron chem, `81` Nemotron phys) + `657` shared replay (from `shortest_natural_sft` non-math) | `wave_g_pool.decontaminate` (5-level on raw text vs public HF copies -> `0` overlaps) + owner `sealed_g1_training_rows_v4.json` (5-level vs local `reference/` -> **`0` overlaps, BUT run WITHOUT `--source-texts`!**) | **AFFECTED BY WRAPPED-PROMPT BUG during local `reference/` check** (`text_hash: {"absent": 1200}` -> short wrapped math/STEM prompts missed exact raw-text match locally, though mitigated by public-HF raw-text 5-level check) | **RECOMMENDED OWNER RE-CHECK:** Re-verify `g1_training_rows_v4.jsonl` with reconstructed `g1_source_texts_v4.jsonl` (`10d58b35...`, `543/543` raw texts recovered, `1,985` candidate texts indexed). |
| **6. `G0 v4` -> `G0 v5`** (Disabled matched exploratory control) | `G0 v4` (`ed685ff5...`, FAIL `1` `near_duplicate` on `dev_math`); **`G0 v5`** (`g0_training_rows_v5.jsonl` `121016b4...`, `g0_source_texts_v5.jsonl` `ed04f27c...`, `dataset_sha256` `9736b246...`) | `G0 v5`: `542` `shortest_natural_sft` math + `658` cleared replay (`#repeat1..#repeat4`, zero new text) | Repaired `wave_g_sealed_check.py --source-texts` (`1,746` candidate texts indexed on v5) | **`G0 v4` NOT CLEARED (`dev_math` FAIL); `G0 v5` PENDING OWNER 5-PART CHECK** (disabled until owner clears all 5 corpora) | Run the paste-safe `G0 v5` 5-part block in `docs/WAVE_G_G0_75STEP_PROTOCOL.md` (Section 4B). |

*Note on Wave D step-125 screen (`manifests/h3_qat_screen_sha256.json`, `144` items):* Evaluation-only in-run screen (`48` `fresh_math_v4` + `96` MMLU-Pro disjoint from Frozen 710); zero optimizer exposure.

---

## 3. Verified Audit Bundles Generated (`$0` CPU-Only, Read-Only over Frozen Inputs)

Generated deterministically by `scripts/edgethink/build_historical_audit_bundles.py` (report: `logs/wave_g_curated/historical_audit_bundles_report.json`), with exact SHA-256 verification of every frozen input and synthetic end-to-end tests in `tests/edgethink/test_historical_audit_bundles.py`:

| Bundle | Candidates File (SHA-256) | `--source-texts` File (SHA-256) | Rows | Raw Prompts Recovered | Candidate Texts Indexed |
|---|---|---|---:|---:|---:|
| **`h3_sft_train_4612`** (Flagship `H3-QAT-4` + `conv_w4_23` train) | `artifacts/historical_audit/h3_sft_train_candidates.jsonl`<br>`9f0e1f9813fd93abba5e21f10bf85ea7d85c64e2f170639526e8c49970a83c58` | `artifacts/historical_audit/h3_sft_train_source_texts.jsonl`<br>`f71c111b17e7beaabd8dae7369228676e0469bbb81e3aea1b0b66eef9eac0dea` | `4,612` | `1,419 / 1,419` math (`+38` whitespace variants) | **`6,069`** |
| **`h3_cal172_and_test137`** (Wave C cal `172` + `shortest_natural_sft` test `137`) | `artifacts/historical_audit/h3_cal172_and_test137_candidates.jsonl`<br>`5e95361457a353a73991103fcbd5f8a927f09230b7ce090f9891a96ff34f8688` | `artifacts/historical_audit/h3_cal172_and_test137_source_texts.jsonl`<br>`b234cb37933a04b533621eb48d21bba3899b993df48415d507db6ac6f819a971` | `309` | `93 / 93` math | **`402`** |
| **`g1_v4_1200`** (Failed `G1 v4` raw-prompt re-verification) | `artifacts/wave_g_curated/g1_training_rows_v4.jsonl`<br>`df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6` | `artifacts/wave_g_curated/g1_source_texts_v4.jsonl`<br>`10d58b3518384d0558aadd1442bff4d5268a46f2a05fca346d4e138b5fb3b382` | `1,200` | `543 / 543` new math/chem/phys | **`1,985`** |

---

## 4. Owner-Only 5-Level Historical Verification Commands (Never Executed by Agent)

Run from the repository root in Windows PowerShell 5.1+ to obtain full 5-level (`exact`, `normalized`, `fuzzy_13gram`, `near_duplicate`, `structural`) clearance for **Flagship `H3-QAT-4`** (`4,612` train + `309` cal/test) and **`G1 v4`** (`1,200` rows) across all 5 evaluation corpora (`MATH-500`, `AIME 2024–2026`, isolated `dev_math`):

```powershell
# Run from repo root by the owner ONLY (Windows PowerShell 5.1+).
# Agents must NEVER execute these commands or read reference/.
# Wrapped in a single & { ... } scriptblock so any failure aborts immediately without executing later lines.
& {
    $ErrorActionPreference = "Stop"

    # Rebuild bundles if artifacts/historical_audit/ or g1_source_texts_v4.jsonl is absent on another checkout:
    if (-not (Test-Path -LiteralPath "artifacts/historical_audit/h3_sft_train_candidates.jsonl") -or
        -not (Test-Path -LiteralPath "artifacts/wave_g_curated/g1_source_texts_v4.jsonl")) {
        python scripts/edgethink/build_historical_audit_bundles.py
        if ($LASTEXITCODE -ne 0) { throw "Failed to build historical audit bundles" }
    }

    $REF_DATASETS = "reference/datasets"
    $expectedHashes = [ordered]@{
        "artifacts/historical_audit/h3_sft_train_candidates.jsonl"            = "9f0e1f9813fd93abba5e21f10bf85ea7d85c64e2f170639526e8c49970a83c58"
        "artifacts/historical_audit/h3_sft_train_source_texts.jsonl"          = "f71c111b17e7beaabd8dae7369228676e0469bbb81e3aea1b0b66eef9eac0dea"
        "artifacts/historical_audit/h3_cal172_and_test137_candidates.jsonl"   = "5e95361457a353a73991103fcbd5f8a927f09230b7ce090f9891a96ff34f8688"
        "artifacts/historical_audit/h3_cal172_and_test137_source_texts.jsonl" = "b234cb37933a04b533621eb48d21bba3899b993df48415d507db6ac6f819a971"
        "artifacts/wave_g_curated/g1_training_rows_v4.jsonl"                  = "df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6"
        "artifacts/wave_g_curated/g1_source_texts_v4.jsonl"                   = "10d58b3518384d0558aadd1442bff4d5268a46f2a05fca346d4e138b5fb3b382"
        "$REF_DATASETS/math500/test.jsonl"                                    = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
        "$REF_DATASETS/aime_2024/data/train-00000-of-00001.parquet"           = "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf"
        "$REF_DATASETS/aime_2025/data/train-00000-of-00001.parquet"           = "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d"
        "$REF_DATASETS/aime_2026/data/train-00000-of-00001.parquet"           = "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e"
        "$REF_DATASETS/splits/dev_math.jsonl"                                 = "342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238"
    }
    foreach ($entry in $expectedHashes.GetEnumerator()) {
        if (-not (Test-Path -LiteralPath $entry.Key)) { throw "Missing required file: $($entry.Key)" }
        $actual = (Get-FileHash -LiteralPath $entry.Key -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "SHA-256 mismatch for $($entry.Key): got $actual, expected $($entry.Value)" }
    }
    Write-Host "All 11 historical audit bundle & reference SHA-256 pins verified."

    $bundles = @(
        @{ Tag = "h3_sft_train"; Cand = "artifacts/historical_audit/h3_sft_train_candidates.jsonl";          Src = "artifacts/historical_audit/h3_sft_train_source_texts.jsonl";          ExpectedCand = 4612; ExpectedTexts = 6069 },
        @{ Tag = "h3_cal_test";  Cand = "artifacts/historical_audit/h3_cal172_and_test137_candidates.jsonl"; Src = "artifacts/historical_audit/h3_cal172_and_test137_source_texts.jsonl"; ExpectedCand = 309;  ExpectedTexts = 402  },
        @{ Tag = "g1_v4";        Cand = "artifacts/wave_g_curated/g1_training_rows_v4.jsonl";                Src = "artifacts/wave_g_curated/g1_source_texts_v4.jsonl";                   ExpectedCand = 1200; ExpectedTexts = 1985 }
    )

    $DEV_TMP = Join-Path $env:TEMP ("edgethink_hist_dev_math_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $DEV_TMP | Out-Null
    New-Item -ItemType Directory -Force -Path "logs/historical_audit" | Out-Null

    $summary = @()
    $reviewItems = @()
    try {
        Copy-Item -LiteralPath "$REF_DATASETS/splits/dev_math.jsonl" -Destination (Join-Path $DEV_TMP "dev_math.jsonl") -Force
        $corpora = @(
            @{ Name = "math500";   RefDir = "$REF_DATASETS/math500";   ExpectedRefs = 500 },
            @{ Name = "aime_2024"; RefDir = "$REF_DATASETS/aime_2024"; ExpectedRefs = 30  },
            @{ Name = "aime_2025"; RefDir = "$REF_DATASETS/aime_2025"; ExpectedRefs = 30  },
            @{ Name = "aime_2026"; RefDir = "$REF_DATASETS/aime_2026"; ExpectedRefs = 30  },
            @{ Name = "dev_math";  RefDir = $DEV_TMP;                  ExpectedRefs = 150 }
        )
        foreach ($b in $bundles) {
            foreach ($c in $corpora) {
                $out = "logs/historical_audit/sealed_$($b.Tag)_$($c.Name).json"
                python scripts/edgethink/wave_g_sealed_check.py --candidates $b.Cand --source-texts $b.Src --reference-dir $c.RefDir --out $out
                if ($LASTEXITCODE -ne 0) { throw "Checker failed on $($b.Tag)/$($c.Name)" }
                $agg = (Get-Content -LiteralPath $out -Raw | ConvertFrom-Json).aggregate
                $outSha = (Get-FileHash -LiteralPath $out -Algorithm SHA256).Hash.ToLowerInvariant()
                $ov = $agg.overlap_by_level
                $ok = (
                    $agg.candidates -eq $b.ExpectedCand -and
                    $agg.decided_ids -eq $b.ExpectedCand -and
                    $agg.kept -eq $b.ExpectedCand -and
                    $agg.excluded -eq 0 -and
                    $agg.excluded_without_text -eq 0 -and
                    $agg.excluded_hash -eq 0 -and
                    $agg.excluded_id -eq 0 -and
                    $agg.excluded_overlap -eq 0 -and
                    $agg.text_hash.absent_with_source -eq $b.ExpectedCand -and
                    $agg.candidate_texts_indexed -eq $b.ExpectedTexts -and
                    $agg.reference_texts_scanned -eq $c.ExpectedRefs
                )
                if (-not $ok) { $reviewItems += "$($b.Tag)/$($c.Name)" }
                $summary += [pscustomobject]@{
                    Bundle       = $b.Tag
                    Corpus       = $c.Name
                    Status       = if ($ok) { "PASS" } else { "REVIEW" }
                    Kept         = "$($agg.kept)/$($agg.candidates)"
                    Excluded     = $agg.excluded
                    ExactNormF13 = "$($ov.exact)/$($ov.normalized)/$($ov.fuzzy_13gram)"
                    NearStruct   = "$($ov.near_duplicate)/$($ov.structural)"
                    CandTexts    = "$($agg.candidate_texts_indexed)/$($b.ExpectedTexts)"
                    RefsScanned  = "$($agg.reference_texts_scanned)/$($c.ExpectedRefs)"
                    ReportSha256 = $outSha
                }
            }
        }
    } finally {
        Remove-Item -Recurse -Force -LiteralPath $DEV_TMP -ErrorAction SilentlyContinue
    }

    $summary | Format-Table Bundle, Corpus, Status, Kept, Excluded, ExactNormF13, NearStruct, CandTexts, RefsScanned -AutoSize
    Write-Host "Report SHA-256 digests (untruncated):"
    foreach ($row in $summary) {
        Write-Host ("  {0,-12} {1,-10} {2,-6} {3}" -f $row.Bundle, $row.Corpus, $row.Status, $row.ReportSha256)
    }
    if ($reviewItems.Count -gt 0) {
        Write-Host "REVIEW REQUIRED on: $($reviewItems -join ', ')"
    } else {
        Write-Host "PASS: All 15 historical 5-level checks cleared with 0 exclusions."
    }
}
```

---

## 5. Remediation & Checkpoint-Impact Protocol (If Owner Run Detects Any Actual Overlap)

Do **not** silently drop rows, weaken matching thresholds, or retroactively edit historical results. If the owner's 5-level audit returns `excluded > 0` on any bundle, classify and remediate strictly as follows:

| Finding Pattern | Affected Checkpoints | Affected Evaluation Claims | Required Remediation |
|---|---|---|---|
| **`h3_sft_train_4612` has `exact`, `normalized`, `fuzzy_13gram`, or genuine `near_duplicate` overlap against `MATH-500` or `AIME 2024–2026`** | `conv_w4_23` (`W4-4`), `H3-Affine-4`, **Flagship `H3-QAT-4`**, `G1 v4`, `G0 v4` (all inherit `shortest_natural_sft` train) | Sealed `MATH-500` / `AIME` claims for every affected checkpoint | **(1)** Preserve all original logs & disclose exact overlap counts transparently; **(2)** Either withhold overlapped items / downgrade sealed benchmark claim OR retrain a clean `conv_w4_23 -> Wave C -> H3-QAT-4` lineage on decontaminated `shortest_natural_sft` before the Dec 13 competition cutoff AND emphasize zero-overlap fresh evaluations (`validation_160_v2`, `eval_80`). |
| **`h3_sft_train_4612` has overlap ONLY against `dev_math` (and `0` against `MATH-500`/`AIME`)** | Same checkpoints (`W4-4`, `H3-Affine-4`, `H3-QAT-4`) | Internal `dev_math` model-selection contrast ONLY (sealed `MATH-500`/`AIME` and `validation_160_v2`/`eval_80` unaffected) | Preserve original logs; report exact `dev_math` overlap count and sensitivity (re-score existing `dev_math` completions with overlapped items excluded using owner-only aggregate mask if needed — no retraining required for sealed benchmark validity). |
| **`h3_sft_train_4612` has `0` `exact`/`normalized`/`fuzzy_13gram`/`near_duplicate` and ONLY `structural` collisions** | Potentially none (high false-positive rate on short arithmetic/algebra skeletons across distinct DeepScaleR vs MATH problems) | Report aggregate `structural` count transparently | Preserve exact threshold and aggregate count; disclose as `unresolved structural-skeleton matches` (do NOT weaken thresholds or expose sealed text to agents; owner may manually inspect locally whether any match is a true problem duplicate). |
| **`h3_cal172_and_test137` ONLY has overlap (and `h3_sft_train_4612` has `0`)** | `H3-Affine-4` / `H3-QAT-4` activation-moment PTQ grid (`calibration_rows`, zero gradient updates) or held-out loss telemetry (`sft_test`, zero model exposure) | Negligible for `sft_test`; minor calibration disclosure for `calibration_rows` | Disclose transparently; if genuine sealed overlap in `calibration_rows`, re-run Wave C affine grid search on clean calibration rows only if warranted. |
| **`g1_v4_1200` ONLY has overlap (and `h3_sft_train_4612` has `0`)** | **`G1 v4` ONLY** (already `NOT QUALIFIED` and retired) | Negative G1 v4 record ONLY; **Flagship `H3-QAT-4` is completely unaffected** | Record amended `G1 v4` sealed audit report alongside original `sealed_g1_training_rows_v4.json`; no impact on flagship release. |

---

## 6. Completed Owner-Only 5-Level Historical & `G0 v5` Audit Results (`2026-12-09`)

All 25 owner-executed 5-level checks (`exact`, `normalized`, `fuzzy_13gram`, `near_duplicate`, `structural` under unmodified `configs/edgethink/wave_g_pool.json`) completed with all bundle and reference SHA-256 pins verified, `0` invalid/missing rows, and full candidate/reference text coverage. Original automated `REVIEW`/`FAIL` reports are preserved intact without modifying thresholds or artifacts.

| Bundle | Corpus (`Refs`) | Automated Status | Kept / Total | Exact / Norm / F13 | Near / Struct | Cand Texts | Sanitized Report Path & SHA-256 |
|---|---|---|---:|---:|---:|---:|---|
| **`h3_sft_train`** (`4,612`) | `MATH-500` (`500`) | **PASS** | `4,612 / 4,612` | `0 / 0 / 0` | `0 / 0` | `6,069` | `logs/historical_audit/sealed_h3_sft_train_math500.json`<br>`944ec99314545c3c03716f6567391cf8151868af1da4c2534c5117ca8a0a2333` |
| **`h3_sft_train`** (`4,612`) | `AIME 24/25/26` (`30` ea) | **PASS (3/3)** | `4,612 / 4,612` | `0 / 0 / 0` | `0 / 0` | `6,069` | `logs/historical_audit/sealed_h3_sft_train_aime_{2024,2025,2026}.json`<br>`aa782accd285ffe1f8f9c243593fa05e4e3ae94b26fdce5b495c68a75fbab9b0` |
| **`h3_sft_train`** (`4,612`) | `dev_math` (`150`) | **REVIEW (`1`)** | `4,611 / 4,612` | `0 / 0 / 0` | **`1` / `0`** | `6,069` | `logs/historical_audit/sealed_h3_sft_train_dev_math.json`<br>`3b9a8bb51ed394bbbf31464980af35dda2814f057ae15d25021129a892d1afda` |
| **`h3_cal_test`** (`309`) | `MATH-500` (`500`) | **REVIEW (`1`)** | `308 / 309` | `0 / 0 / 0` | **`1` / `0`** | `402` | `logs/historical_audit/sealed_h3_cal_test_math500.json`<br>`1dfd37336ab3b7134b74e15ad8ebe4922ded654291fee035e7df74e4169f4818` |
| **`h3_cal_test`** (`309`) | `AIME 24/25/26` (`30` ea) | **PASS (3/3)** | `309 / 309` | `0 / 0 / 0` | `0 / 0` | `402` | `logs/historical_audit/sealed_h3_cal_test_aime_{2024,2025,2026}.json`<br>`0cdd29e259a5e3438a281d2f340c5ee2403aad13a2e1b5b08e86b4e6c3461410` |
| **`h3_cal_test`** (`309`) | `dev_math` (`150`) | **PASS** | `309 / 309` | `0 / 0 / 0` | `0 / 0` | `402` | `logs/historical_audit/sealed_h3_cal_test_dev_math.json`<br>`866a62c5b8cc2e090c7c454f39619303735d5343c543e78a5008214a4ef773bd` |
| **`g1_v4`** (`1,200`) | `MATH-500` (`500`) | **PASS** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,985` | `logs/historical_audit/sealed_g1_v4_math500.json`<br>`7423888f91d1a8f09cf1abdf4aff4e53a5c943127cee880969d06bae6a09e94b` |
| **`g1_v4`** (`1,200`) | `AIME 24/25/26` (`30` ea) | **PASS (3/3)** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,985` | `logs/historical_audit/sealed_g1_v4_aime_{2024,2025,2026}.json`<br>`0035b371c1f40eda6a069fd60f1521ceaf76a2c64e3c908df7188a01f01eb124` |
| **`g1_v4`** (`1,200`) | `dev_math` (`150`) | **PASS** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,985` | `logs/historical_audit/sealed_g1_v4_dev_math.json`<br>`c80960dc929f97db9a7974ad75f0167b0b882b77169f5e2f38ac99f6401d8f52` |
| **`g0_v4`** (`1,200`, superseded) | `MATH-500` (`500`) | **PASS** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,747` | `logs/wave_g_curated/sealed_g0_v4_math500.json`<br>`6ffa3e21c4d35b6c211efd7df30f40c9c0dba0270bc8cf18383bb3ce7bece465` |
| **`g0_v4`** (`1,200`, superseded) | `AIME 24/25/26` (`30` ea) | **PASS (3/3)** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,747` | `logs/wave_g_curated/sealed_g0_v4_aime{2024,2025,2026}.json`<br>`b6b1c9fca8bea9b4c9f0a34dfb47071cab43078b830c912508e2d8b391b0f1dd` |
| **`g0_v4`** (`1,200`, superseded) | `dev_math` (`150`) | **FAIL (`1`)** | `1,199 / 1,200` | `0 / 0 / 0` | **`1` / `0`** | `1,747` | `logs/wave_g_curated/sealed_g0_v4_dev_math.json`<br>`7b8da6678c48d4b9d3e8b321db53e6f9e7eafaaeed3618783edbd74dab833d2f` |
| **`g0_v5`** (`1,200`, 5/5 cleared) | `MATH-500` (`500`) | **PASS** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,746` | `logs/wave_g_curated/sealed_g0_v5_math500.json`<br>`9ed6a74ee4489603857b99c49d1406f6e5c5bc326e78edf45d58d6e70a1b32c2` |
| **`g0_v5`** (`1,200`, 5/5 cleared) | `AIME 24/25/26` (`30` ea) | **PASS (3/3)** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,746` | `logs/wave_g_curated/sealed_g0_v5_aime{2024,2025,2026}.json`<br>`5aec339bc20a9f3c03d5444f7fabf1439af5a5cc3239ccbbe5328d7b43f52bd2` |
| **`g0_v5`** (`1,200`, 5/5 cleared) | `dev_math` (`150`) | **PASS** | `1,200 / 1,200` | `0 / 0 / 0` | `0 / 0` | `1,746` | `logs/wave_g_curated/sealed_g0_v5_dev_math.json`<br>`9eae60b8da9031883403e099f401082092382b607bec36e6d735f5736bf09b37` |

*Note:* Identical sanitized report digests across `AIME 2024`, `2025`, and `2026` within a bundle are expected because `wave_g_sealed_check.py` emits deterministic sanitized JSON without reference filenames/paths, and all three AIME splits have `30` reference texts and `0` exclusions.

---

## 7. Non-Sealed Candidate Provenance & Parameter / Calibration / Selection Influence

Traced strictly from sanitized reports and non-sealed training/calibration/held-out artifacts (zero `reference/` access):

### A. `h3_cal_test` vs `MATH-500` -> `sft_test::train_math/35022/s0`
- **Origin (Calibration vs. Held-Out Test):** **100% from the `137` held-out test rows (`shortest_natural_sft/dataset[test]` row `4` = `mix_75_25_v4/heldout.jsonl` row `4`), and `0%` from the `172` Wave C activation calibration rows (`calibration_rows.jsonl`).** Every `wave_c_cal::*` row (`172/172`) was `"keep"` across all 5 corpora.
- **Training-side candidate metadata:** Raw unwrapped 12-word prompt (`8` word-5-shingles): `"Determine the number of ways to arrange the letters of the word COMBINATION."` Wrapped `user_sha256`: `8b7fe717f14e4a08bcb275dc1f0e6493777e1074c2e1e630308bd8d9d41476f1`; `assistant_sha256`: `6a036809feec9506fd167644d01213cacbc98970549ed37091373aedda5f4511` (`914` chars, `1,688` supervised / `1,730` rendered tokens, `teacher:google/gemma-4-E4B-it@4ecc2ba6`). Missed by 3-level `data.dedup` because 12 words `< 13` (`fuzzy_13gram` ineligible) and 0 digits (`structural = 0`).
- **Presence across non-sealed splits:**
  - **ABSENT (`0` hits)** in: `shortest_natural_sft/dataset[train]` (`4,612`), `calibration_rows.jsonl` (`172`), `mix_55_22_13_10_correct` (Pilot B1), `groups.jsonl`, `mix_75_25_v4/dataset[train]`, `opd_w3_g32`, `smpo_21d_arm_b`, `g0_dataset_v4/train`, `g0_dataset_v5/train`, `g1_dataset_v4/train`, and `h3_qat_23/screen/screen.jsonl` (`144`).
  - **PRESENT ONLY** in `shortest_natural_sft/dataset[test]` (row `4`: `1/137 = 0.7299%` of rows, `1,688 / 190,655 = 0.8854%` of supervised tokens) and diagnostic `artifacts/act_calibration/rows/probe_rows.jsonl` (row `12` of `32`: `1,688 / 52,021 = 3.2448%` of probe tokens; read-only `teacher_kl_probe.py`). *(Disjoint footnote: appeared in retired Dec 2–3 `mix_75_25_v3/mix.jsonl` row `6029` for Runs A/B/C, whose weights were never inherited by `conv_w4_23`, `Pilot B1`, `H3-Affine-4`, or `H3-QAT-4`, all initialized directly from stock `google/gemma-4-E4B-it@4ecc2ba6`.)*
- **Parameter, calibration, and selection influence:**
  - **Model weights / gradients (`conv_w4_23`, `H3-Affine-4`, `H3-QAT-4`, `Pilot B1`, `G1 v4`):** **Strictly zero** (`eval_dataset` under `torch.no_grad()` only; no `load_best_model_at_end`, `EarlyStoppingCallback`, or `ReduceLROnPlateau`).
  - **Wave C PTQ activation calibration (`affine_params_conv_w4_h3_affine.safetensors`):** **Strictly zero** (`0/172` in `calibration_rows.jsonl`).
  - **Continuation gates & selection:** `conv_w4_23` ran unconditionally to step 350; `H3-QAT-4` step-125 continuation gate used `held_out_loss` as 1 of 5 inputs (`0.395619 -> 0.393385`, delta `-0.002234`) alongside the completely disjoint 144-item behavioral screen (`math_accuracy 0.3958 -> 0.4583`, `+6.25 pp`) and unconditionally exported step 250; `G1 v4` step-75 stop gate surged `+0.039058` (`0.385900 -> 0.424958`) and independently failed Stage D behavioral eval (`dev_math -14.00 pp`, `MMLU-Pro -4.17 pp`). Final flagship selection relied on Frozen 710, `validation_160_v2`, `eval_80`, and serving/memory benchmarks (`0` hits).

### B. `h3_sft_train` & `g0_v4` vs `dev_math` -> `sft20a/train_math_v4/38597/g1`
- **Shared provenance:** **Byte-for-byte identical training row AND identical matched `dev_math` reference record** across `h3_sft_train` (index `3716` of `shortest_natural_sft/dataset[train]`) and `g0_v4` (index `744` of `g0_training_rows_v4.jsonl`), verified by `cross_case_equivalence` (`same_candidate_id = true`, `same_candidate_user_sha256 = true`, `same_candidate_assistant_sha256 = true`, `same_matched_references = true`).
- **Training-side candidate metadata:** Raw unwrapped 12-word prompt (`8` word-5-shingles): `'How many distinct arrangements of the letters in the word "monkey"\' are there?'`. Wrapped `user_sha256`: `9e14381bb36240ed1b0d1366ac375a8fbf8d2795bd43c65ccba277871f07246f`; `assistant_sha256`: `9c71dc889dbd5d2864b195b3d4536f7a60421c555d5aaee41bb53dd9c3e8e059` (`643` chars, `473` supervised / `516` rendered tokens). Lineage: `fresh_math_v4.jsonl` (row `411`, `source_index=38597`) -> `pools_v4/math.jsonl` (`2591`) -> `mix_75_25_v4/mix.jsonl` (`6239`) -> `groups.jsonl` (`448`, `g1`) -> `shortest_natural_sft/dataset[train]` (`3716`) -> `g0_training_rows_v4.jsonl` (`744`). Absent from `Pilot B1`, `calibration_rows`, `probe_rows`, `dataset[test]`, `G1 v4`, `G0 v5`, `screen.jsonl`, and all 4 sealed benchmarks (`MATH-500`, `AIME 2024–2026`).
- **Exact gradient exposure timing** (replayed via `torch.randperm(4612, seed=42)` and verified to **`0`-token error** against logged GPU `num_unmasked_output_tokens_seen` at step 50 [`493,452`] and step 301 [`7,295`]):
  - Index `3716` lands at **draw position `2,400` = optimizer step `301`** (first item of step 301's 8-row batch).
  - **`conv_w4_23` (`W4-4`, 350 steps = draws `0..2799`):** Trained on it **once** at step `301/350` at late-cosine `lr = 1.373e-7` (`5.49%` of peak LR `2.5e-6`), contributing `473 / 7,295` (`6.48%`) of step 301 and `473 / 3,307,137` (**`0.0143%`**) of total supervised tokens.
  - **`H3-Affine-4` (Wave C):** `0` calibration-row exposure; inherits `conv_w4_23` step-350 master (`acb4226f...`).
  - **Flagship `H3-QAT-4` (Wave D, 250 steps = draws `0..1999`, `2,390,919` tokens):** **Never drew `sft20a/train_math_v4/38597/g1` during Wave D QAT** (`2,400 >= 2,000`); inherited only via its step-0 initialization from `conv_w4_23` step 350.
  - **`G0 v4` (disabled, never launched):** Would have drawn it at `seed=42` draw `544` (step `69`); excluded in `G0 v5` (`9736b246...`, 5/5 automated PASS).

---

## 8. Owner-Only Manual Adjudication Evidence (`2026-12-09T05:52:24Z`)

- **Tooling & Verification:** `scripts/edgethink/adjudicate_historical_contamination.py` (tested by `tests/edgethink/test_adjudicate_historical_contamination.py`, `6/6` CPU tests passing on synthetic fixtures with live PowerShell 5.1 stream separation, fail-closed SHA-256 pin verification, closed-vocabulary validation, and zero-leakage assertions).
- **Sanitized Evidence Artifact:** `logs/historical_audit/owner_adjudication_sanitized.json` (SHA-256 **`2d2ae878102162462e29e98b5b5a285e8bbf1c0dca47717837ca105a6663bb22`**, schema `edgethink.historical_contamination_adjudication.v1`, `all_pinned_hashes_verified: true`, zero reference questions/answers/IDs/filenames/n-grams/hashes).

| Case ID | Bundle / Origin Split | Corpus | Flagged Candidate ID | Automated Flag (`wave_g_sealed_check`) | Trigger / Variant (`max_jacc`, `max_cont`) | Owner Classification | Same Answer or Isomorphic? |
|---|---|---|---|---|---|---|---|
| **`h3_sft_train_dev_math`** | `h3_sft_train` (`dataset[train]`, idx `3716`) | `dev_math` | `sft20a/train_math_v4/38597/g1` | `REVIEW` (`near_duplicate`, `1` ref) | `jaccard` on `raw` (`0.5000`, `0.6667`) | **`template_similarity`** | **`no`** |
| **`h3_cal_test_math500`** | `h3_cal_test` (`dataset[test]`, idx `4`; `0/172` cal) | `math500` | `sft_test::train_math/35022/s0` | `REVIEW` (`near_duplicate`, `1` ref) | `jaccard,containment` on `both` (`0.8000`, `0.8889`) | **`template_similarity`** | **`no`** |
| **`g0_v4_dev_math`** | `g0_v4` (`g0_training_rows_v4.jsonl`, idx `744`) | `dev_math` | `sft20a/train_math_v4/38597/g1` | `FAIL` (`near_duplicate`, `1` ref; same ref as Case 1) | `jaccard` on `raw` (`0.5000`, `0.6667`) | **`template_similarity`** | **`no`** |

- **Aggregate Adjudication Outcome:** `total_flagged_cases = 3`, `unique_flagged_candidate_corpus_pairs = 2`, **`template_similarity = 3`**, **`genuine_duplication = 0`**, **`materially_equivalent = 0`**, **`false_positive = 0`**, **`unresolved = 0`**; `any_genuine_or_equivalent_in_{train,calibration,heldout_test,sealed_math500} = false`, `any_unresolved = false`.

---

## 9. Sensitivity Analyses (Demonstrated Findings vs. Explicit Assumptions)

Because owner adjudication confirmed **`0` genuine duplicates and `0` materially equivalent problems**, original evaluation denominators (`n = 137` held-out test, `n = 150` `dev_math`) remain valid and unmodified. The leave-one-out (LOO) analyses below serve as conservative robustness stress tests ("what if the flagged `template_similarity` row were excluded anyway?"), explicitly separating **demonstrated empirical/algebraic findings** from **assumptions and unmeasured bounds**.

### A. Held-Out Continuation-Gate & Diagnostic KL Sensitivity (`sft_test::train_math/35022/s0`)

**Demonstrated findings (non-sealed `artifacts/h3_qat_23/train/train_report.json`, `artifacts/wave_g_23/g1_cur1/train/train_report.json`, `artifacts/predictive_compression_23f/p02_run3/*_compression.json`, and `artifacts/act_calibration/act_full/probe_kl.json`):**
1. **Exact batch-2 structure & row-4 weight:** In Halo SFT evaluation (`per_device_eval_batch_size: 2`, `137` sequential rows -> 68 pairs + 1 singleton), `dataset[test]` row `4` (`1,688` supervised tokens) pairs with row `5` (`tool_calling/func-calling/edc50778-.../on`, `527` supervised tokens), giving row `4` an exact within-batch token share of `76.21%` and effective linear weight `w_hf = (2 / 137) × 0.7621 = 0.011125` (`1.1125%`; vs global token share `w_tok = 1,688 / 190,655 = 0.008854` and row share `w_row = 1 / 137 = 0.007299`). Sequential batch-2 sample-weighted NLL on packed Track-2 files matches logged in-run `held_out_loss` within `0.0017–0.0024` nats across all three checkpoints (`0.3974` vs `0.3956` step 0; `0.3879` vs `0.3859` step 250; `0.4274` vs `0.4250` G1 step 75; residual reflects packed INT4 vs BF16 PLE).
2. **Exact empirical Track-2 LOO (`137 -> 136`, in-place drop of row `4` preserving the other 68 batch pairings):**
   - Row `4` measured conditional NLL: `0.153517 nats` (`h3_affine_4`, step 0) -> `0.148634 nats` (`h3_qat_4`, step 250; **`Δ = -0.004883 nats`**) -> `0.212899 nats` (`g1_cur1`, step 75; **`Δ = +0.064265 nats`** vs `h3_qat_4`).
   - `h3_qat_4 - h3_affine_4` delta (`137 -> 136`): token-weighted `-0.009335 -> -0.009374 nats` (`-0.013467 -> -0.013524 bpt`, `-0.43%` shift; gain slightly **larger**); HF batch-2 `-0.009522 -> -0.009557 nats` (`-0.36%` shift); unweighted row-mean `-0.011603 -> -0.011653 nats` (`-0.43%` shift).
   - `g1_cur1 - h3_qat_4` delta (`137 -> 136`): token-weighted `+0.051072 -> +0.050954 nats` (`+0.073681 -> +0.073511 bpt`, `-0.23%` shift); HF batch-2 `+0.039525 -> +0.039054 nats` (`-1.19%` shift); unweighted row-mean `+0.029361 -> +0.029104 nats` (`-0.87%` shift).
3. **Algebraic gate-flip break-even bounds:**
   - **`H3-QAT-4` step-125 continuation gate (`0.395619 -> 0.393385`, `Δ = -0.002234 nats`):** Flipping `stop_when_held_out_loss_is_above_step0` (`Δ_136 >= 0`) requires row `4` alone to drop by **`<= -0.2008 nats`** (HF batch-2), **`<= -0.2523 nats`** (token-weighted), or **`<= -0.3060 nats`** (row-weighted). Because cross-entropy NLL is strictly `>= 0` and row `4`'s measured packed step-0 NLL is only **`0.153517 nats`** (`< 0.2008`), **even an impossible drop to `0.0000 nats` at step 125 cannot flip the gate**; row `4`'s actual 250-step drop (`-0.004883 nats`) is `41×`–`63×` smaller than required.
   - **`G1 v4` step-75 stop gate (`0.385900 -> 0.424958`, `Δ = +0.039058 nats`):** Flipping the stop gate (`Δ_136 <= 0`) requires row `4` to surge by **`>= +3.5107 nats`** (HF batch-2), **`>= +4.4114 nats`** (token-weighted), or **`>= +5.3509 nats`** (row-weighted) — **`55×`–`83×` larger** than row `4`'s actual `+0.064265 nats` increase.
4. **Diagnostic `probe_kl.json` (32 held-out rows, row `12` = `train_math/35022/s0`, `1,688 / 52,021 = 3.2448%` tokens):** Exact 31-row LOO shifts every candidate's mean KL by `+0.00083` to `+0.00229` nats (`stock_w4_attn_down_act` `0.114652 -> 0.115941` vs `stock_w4_attn_down_mse` `0.121412 -> 0.122823`) and preserves the **exact 6-model ranking** identically.

**Explicit assumptions / unmeasured caveats:**
- In-run `trainer_metrics_stage1.json` logs only the aggregate 69-batch `eval_loss`, not per-row step-125 BF16-PLE losses. The step-0/step-250/step-75 per-row NLLs come from P0.2 Track-2 packed PLE-INT4 artifacts (`p02_run3`), assuming step-0 BF16-PLE NLL on row `4` does not exceed packed PLE-INT4 (`0.1535 nats`) by more than `+0.047 nats` (global BF16-PLE vs INT4-PLE offset is `-0.0018 nats`).
- In-place batch-2 LOO keeps the remaining 68 sequential batch pairings fixed to isolate row `4`'s effect from sequential re-pairing noise (`+0.00115 nats` if all 66 subsequent uneven-length pairs are shifted by one position).

### B. Historical `dev_math`, Statistical Contrasts & Offline EAC Sensitivity (`sft20a/train_math_v4/38597/g1`)

**Demonstrated findings (`logs/23f/three_seed_baselines.json`, `logs/23e/three_seed_contrasts.json`, `logs/wave_g_curated/g1_cur1_eval/seed0_vs_h3qat4.json`, `logs/eac/w2_eac_offline_audit.json`):**
- **Primary adjudication conclusion:** Owner adjudication established `template_similarity` (`same_answer_or_isomorphic: no`) and minimal prior exposure (`conv_w4_23` step `301/350` once at `lr = 1.373e-7`, `0.0143%` tokens; `0` draws during Wave D `H3-QAT-4`). Therefore **no contamination occurred** and original `n = 150` results remain canonical.
- **Conservative worst-case 1-item LOO envelope (`n = 150 -> 149`, preserving original denominators as primary):** Dropping any single item (`x_i ∈ [0, 1]`, paired `d_i ∈ [-1, +1]`) shifts single-model accuracy by at most `<= 0.67 pp` and paired contrasts by `(1 + |Δ|) / 149` (`~0.67–0.77 pp`):

| Comparison / Gate (`dev_math`, `n = 150`) | Observed (`n = 150`) | Worst-Case LOO (`n = 149`) | Decision / Significance Impact |
|---|---|---|---|
| `H3-QAT-4 vs Google W4 QAT` (`strict`, Holm primary) | `+16.89 pp` `[+11.11, +22.89]` (`p_holm = 0.0024`) | `[+16.33, +17.67] pp` | **Invariant:** Holm significance (`p_holm << 0.05`) unthreatened. |
| `G1 v4 vs H3-QAT-4` (seed 0 `strict` / `relaxed`) | `-14.00 pp` `[-22.67, -6.00]` (`64/150`, `65/150`) | `[-14.77, -13.42] pp` | **Invariant:** `G1 v4` still misses floors (`>= 82`/`84`) by `17–19` items (`NOT QUALIFIED`). |
| `H3-QAT-4 vs H3-Affine-4` (`strict` / `relaxed`) | `+2.22 pp` (`p_holm = 1.0`) / `+2.00 pp` | `[+1.57, +2.91]` / `[+1.34, +2.68] pp` | **Invariant:** Already non-significant. |
| `H3-QAT-4 vs Stock BF16` (`strict` / `relaxed`) | `+5.33 pp` `[+0.22, +10.44]` / `-3.33 pp` `[-8.00, +1.33]` | `[+4.70, +6.04]` / `[-4.03, -2.68] pp` | **Transparent note:** Strict point estimate stays strongly positive, but the marginal `+0.22 pp` strict CI lower bound could touch/cross zero under a hypothetical worst-case item drop (strict delta is already attributed to `boxed_valid` formatting). |
| **EAC within-problem brevity sign test** (`H3-QAT-4` / `H3-Affine-4` / `W4-4`) | `27/35` (`p = 0.0019`) / `32/46` (`p = 0.0114`) / `27/37` (`p = 0.0076`) | `26/34` (**`p = 0.0029`**) / `31/45` (**`p = 0.0161`**) / `26/36` (**`p = 0.0113`**) | **Invariant:** Every `shortest_natural_sft`-lineage brevity lift stays statistically significant (`p < 0.003` for `H3-QAT-4`). |
| **EAC Gate 1** (`>= +4.00 pp` relaxed recovery) | `consensus_length_tiebreak` `+6.67 pp`; `rec eta=0.05` `+4.22 pp`; `early_abort P=3072` `+4.00 pp` | `[+6.04, +7.38] pp`; `[+3.58, +4.92] pp`; `[+3.36, +4.70] pp` | **Gate 1 PASS preserved** (`consensus_length_tiebreak >= +6.04 pp`); marginal `eta=0.05` points sit within `0.67 pp` of `+4.00 pp` (noted transparently). |
| **EAC Gate 2** (adaptive > random) | `rec eta=0.16` `+1.37 pp` `[+0.21, +2.79]` (`MMLU-Pro` `+1.34 pp`) | `[+0.71, +2.05] pp` (`MMLU-Pro` unchanged) | **Transparent note:** `dev_math` point estimate stays positive, though marginal `+0.21 pp` CI lower bound could touch zero under worst-case drop; `MMLU-Pro` has `0` overlap. |
| **EAC Gate 3** (iso-BF16 `>= 60%`) | `early_abort P=3072` `60.67%` (`91.0/150`) vs BF16 `60.00%` | **`[60.40%, 61.07%]`** | **Invariant:** Remains `>= 60.0%` even in worst case. |
| **EAC Gate 4** (verifiable disagreements) | `9/67` (`+1/150` ceiling) — **FAIL** | Unchanged | **Invariant:** Already failed on `dev_math`. |

**Explicit assumptions / unmeasured caveats:**
- Agents strictly maintain zero `reference/` access and therefore do **not** know which `1` of the `150` `dev_math` items triggered `template_similarity`; the LOO table above is an adversarial worst-case envelope across all `150` items rather than an item-specific recomputation.
- For EAC's grouped 5-fold CV controllers (`recoverability_oof`, `early_abort`), logistic regression weights were not re-fit after dropping a sealed item ID (`1` problem = `1/120 = 0.83%` of each training fold, treated as a small second-order perturbation alongside the exact `1/149` score bound). The planned post-freeze 3×3 live EAC study evaluates on a **fresh disjoint 100-item split**, so it is independent of `dev_math`.

---

## 10. Final Remediation Disposition & Governance Status

- **Checkpoint / Retraining Disposition:** **No retraining, no recalibration, no checkpoint weight edits, and `$0.00` remediation spend required.** All 3 historical/G0 automated `near_duplicate` flags are closed with verified owner manual adjudication (`template_similarity`, `same_answer_or_isomorphic: no`), and `G0 v5` separately cleared all 5/5 automated checks (`0` exclusions).
- **Preserved Audit Trail:** Original automated sanitized reports (`sealed_h3_sft_train_*.json`, `sealed_h3_cal_test_*.json`, `sealed_g1_v4_*.json`, `sealed_g0_v4_*.json`, `sealed_g0_v5_*.json`), original evaluation denominators (`n = 150`, `n = 137`), unmodified matching thresholds (`configs/edgethink/wave_g_pool.json`), and manual adjudication evidence (`logs/historical_audit/owner_adjudication_sanitized.json`, SHA-256 `2d2ae878...`) are all preserved intact.
- **Standing Gates:** Flagship `H3-QAT-4` clears the historical contamination audit gate. `competition/submission.yaml` retains `final_review: false` pending explicit owner authorization and remaining pre-submission checks. This audit patch leaves `configs/edgethink/wave_g_g0_curated.yaml` untouched (`G0 v5` cleared 5/5 automated checks and is managed separately by the main agent).
