# Wave G — Matched 75-Step Exploratory G0 Protocol Amendment

**Status:** **PREPARED ONLY — DISABLED PENDING OWNER SCOPED CONTAMINATION CHECK AND SEPARATE LAUNCH AUTHORIZATION.**  
`configs/edgethink/wave_g_g0_curated.yaml` retains `wave_g.dataset_sha256: null` (training refused by launcher until owner-cleared). Zero training launched.

---

## 1. Epistemic Classification & Purpose

- **Explicit exploratory amendment (post-G1):** The original Wave G protocol specified a 150-step G1 run with an exposure-matched 150-step G0 continuation control. Because G1 v4 (`6b1836646c8590431151bcbc`) was stopped at **step 75** by the pre-registered held-out loss gate (`0.3859 -> 0.4250`) and scored **NOT QUALIFIED** at Stage D (`dev_math` `64/150` [`-14.00 pp`], `MMLU-Pro` `140/240` [`-4.17 pp`]), this amendment specifies a **75-step exploratory matched continuation control (G0)** executed *after* observing G1's failure. It is explicitly classified as an **exploratory post-hoc causal control**, NOT a pre-registered 75-step confirmatory design.
- **Scientific question:** Disentangle whether G1 v4's step-75 regression came from (a) **off-policy / supervision-distribution mismatch** of the curated external STEM/math rows vs (b) **general continuation drift / fixed-affine grid saturation** from continuing H3-QAT-4 for 75 additional QAT-SFT steps on in-distribution `shortest_natural_sft` data.

---

## 2. Exact Schedule & Hyperparameter Match to G1 v4

To match G1 v4's actual optimization trajectory across steps `1..75` **without distorting the learning-rate schedule**, G0 MUST keep the original 150-step cosine schedule and stop cleanly at the step-75 pause (NEVER compress cosine into `max_steps: 75`):

| Parameter | G1 v4 (Actual Executed) | G0 v4 75-Step Exploratory Protocol | Match Status |
|---|---|---|---|
| Start master | `h3_qat_23/train/decoder_master.safetensors` (`c109dac1...bc34`) | Identical | Exact |
| Fixed affine W3 g=32 grid | `affine_params_conv_w4_h3_affine.safetensors` (`3049efa3...84bc`) | Identical (84 gate/up layers) | Exact |
| Live symmetric W4 g=64 | 174 attention/down layers; 1,818 non-decoder tensors frozen BF16 | Identical | Exact |
| Step-0 fake-quant digest | `441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe` | Identical | Exact |
| Optimizer / LR / schedule | `AdamWBF16`, `lr = 2.0e-6`, `cosine`, `max_steps = 150`, `warmup_steps = 11`, `weight_decay = 0.0`, `max_grad_norm = 1.0`, `seed = 42` | **Identical** (`max_steps = 150`, stopped at step 75) | Exact LR curve over steps `1..75` |
| Effective batch / updates | `2 x 4 = 8` rows/step; `75` steps = `600` rows | **Identical** (`75` steps = `600` rows) | Exact |
| Eval / screen schedule | Held-out loss at steps `0, 30, 60, 75`; full screen (`48` math / `96` MCQ) at steps `0` and `75` | Identical | Exact |
| Driver requirement | Stopped at `pause_step = 75` via held-out loss gate | Add explicit `--stop-at-pause` flag in `wave_g_train.py` (5 lines, gated before launch) so G0 stops deterministically at step 75 even if held-out loss does not rise above step 0, while preserving full screen (not `--stop-at-step`, which activates `smoke=True` reduced screens) | Required pre-launch code check |

---

## 3. Frozen G0 v4 Artifact Identity, Owner Check Outcome & Minimal G0 v5 Decontamination Amendment

### 3A. Frozen `G0 v4` Artifacts (Preserved Unmodified) & Owner 5-Part Check Outcome (`be8b72e9`)

All `G0 v4` artifacts remain preserved completely unmodified:
- Arrow dataset directory: `artifacts/wave_g_curated/g0_dataset_v4/dataset` (`dataset_sha256`: `269352d4e46387a52642424ec277e9c78859cff5ac8439a6ea1ce0a91b5f3143`)
- Messages file: `artifacts/wave_g_curated/g0_training_rows_v4.jsonl` (`ed685ff5fc03734549237c6a065e4bf0cea984e2ce21955dfe145db4045f1023`)
- Fingerprint ledger: `artifacts/wave_g_curated/g0_id_text_map_v4.jsonl` (`b0702dabc4d4f019e98649851196c1e14011290ed398038041178cffdbc13887`)
- Source-texts map: `artifacts/wave_g_curated/g0_source_texts_v4.jsonl` (`8e558ae6a6e81d4d7ed74e0e8d57b8b0f9b9a70e65b95a779d8b66efc61088f2`, `1,747` candidate texts indexed)
- Full rows JSONL: `artifacts/wave_g_curated/g0_dataset_v4/rows.jsonl` (`9b10f166f292763a1e81a6034dff5fad9c0b3c10190d136740c883963ce95a1b`)

**Owner-operated `G0 v4` 5-part check results (using repaired checker at `be8b72e9`; all 9 file SHA-256s verified):**
- `MATH-500` (`500` refs): **PASS** (`1,200/1,200` retained, `0` overlaps; report `logs/wave_g_curated/sealed_g0_v4_math500.json`, SHA-256 `6ffa3e21c4d35b6c211efd7df30f40c9c0dba0270bc8cf18383bb3ce7bece465`)
- `AIME 2024 / 2025 / 2026` (`30` refs each): **PASS** (`1,200/1,200` retained, `0` overlaps each; reports `sealed_g0_v4_aime{2024,2025,2026}.json`, SHA-256 `b6b1c9fca8bea9b4c9f0a34dfb47071cab43078b830c912508e2d8b391b0f1dd`)
- `dev_math` (`150` refs): **FAIL** (`1,199/1,200` retained, `1` `excluded_overlap`: `near_duplicate=1`, `exact=0`, `normalized=0`, `fuzzy_13gram=0`, `structural=0`; report `logs/wave_g_curated/sealed_g0_v4_dev_math.json`, SHA-256 `7b8da6678c48d4b9d3e8b321db53e6f9e7eafaaeed3618783edbd74dab833d2f`)

**Flagged candidate (identified from sanitized report + non-sealed training artifacts only):**
- **ID:** `sft20a/train_math_v4/38597/g1` (row index `744` of `1,200`; `seed=42` first-half draw position `544`; group `train_math_v4/38597` from `fresh_math_v4.jsonl` / `groups.jsonl`).
- **Raw unwrapped prompt (`12` words):** `How many distinct arrangements of the letters in the word "monkey"' are there?` (wrapped `text_sha256`: `9e14381bb36240ed1b0d1366ac375a8fbf8d2795bd43c65ccba277871f07246f`, `473` supervised / `516` rendered tokens, non-sealed answer `720`).
- **Why the repaired checker caught it:** The raw prompt has `12` words (`< 13`, so `fuzzy_13gram` cannot fire) and no digits (`structural=0`); recovering the unwrapped prompt via `--source-texts` enabled word-shingle `near_duplicate` matching against `dev_math`.
- **Historical lineage disclosure:** `sft20a/train_math_v4/38597/g1` is also present in `shortest_natural_sft` `train` (`h3_sft_train_4612`, which trained `conv_w4_23` and Flagship `H3-QAT-4`), is NOT in `G1 v4`, NOT in `calibration_rows`, and had `0` overlaps with `MATH-500` and `AIME 2024–2026`.

### 3B. Minimal Deterministic Decontaminated Revision: `G0 v5`

Built deterministically via `python scripts/edgethink/wave_g_curated.py finalize-g0 --pin-v4 --version v5 --sealed logs/wave_g_curated/sealed_g0_v4_*.json --source-report logs/wave_g_curated/g0_source_texts_v5_report.json`:
- **Rule (zero replacement-data risk):** Remove `sft20a/train_math_v4/38597/g1` at **row index `744`** and substitute **in-place** the next distinct already-cleared base replay row in `sha256('wave_g|replay|' + id)` order (exact same deterministic rule used for `G1 v3`/`v4` `finalize`, max multiplicity `2`): `instruction_following/personas_IF_7rb3xv8vyxovjw1zicqn1tkp/off#repeat4` (`44` supervised / `159` rendered tokens; verified `"keep"` in all 5 `G0 v4` checks and `sealed_g1_training_rows_v4.json`).
- **Zero new unchecked source text:** Every single text string in `G0 v5` is a strict subset of the `1,199` rows already cleared across `MATH-500`, `AIME 2024–2026`, and `dev_math`.
- **Original training schedule preserved 100%:** `1,200` rows = 1 epoch of `150` steps (`wave_g_train.check_arm` passes with `0` problems; `max_steps=150`, `warmup_steps=11`, `lr=2.0e-6`, `seed=42`, `--stop-at-pause` at step `75`).
- **In-place index stability:** `1,199/1,200` rows stay at their exact prespecified `G0 v4` indices; **`599/600` rows in the `seed=42` first-half (steps `1..75`) draw are identical to `G0 v4`** (only draw position `544` changes).
- **Documented protocol amendment (`G0 v4 -> G0 v5`):** Replay rows increase from `657 -> 658` (`+1` single-repeat cleared replay row `#repeat4`, `+44` tokens = `+0.011%` replay tokens; `identical_replay_ids` becomes `false` by this single repeat while preserving all `657` `G1 v4` replay rows); continuation math rows decrease from `543 -> 542` (`-473` tokens = `-0.057%` math tokens).

**Frozen `G0 v5` artifact identities (`artifacts/wave_g_curated/manifest_g0_v5.json`):**
- Arrow dataset directory: `artifacts/wave_g_curated/g0_dataset_v5/dataset`
- Registered `dataset_sha256` (`g0_dataset_v5/manifest.json`): **`9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e`**
- Messages file for owner contamination check: `artifacts/wave_g_curated/g0_training_rows_v5.jsonl` — SHA-256 **`121016b42850709b09cb6b5820672dbb87d36c5f0bc7eb7e889d5701f2281391`**
- Fingerprint ledger (hash-only): `artifacts/wave_g_curated/g0_id_text_map_v5.jsonl` — SHA-256 **`154275039c421f1613c093153e87f2f8e23c29454e8bde1af3af054f6c73bcec`**
- Reconstructed `texts`-schema `--source-texts` map: `artifacts/wave_g_curated/g0_source_texts_v5.jsonl` — SHA-256 **`ed04f27c13371bdd49b4831349e80311049a50ad4b307cc846ded80d02020164`** (`1,200` rows, `1,200/1,200` fingerprints verified, `542` unwrapped math prompts recovered + `4` outer-whitespace variants, **`1,746`** candidate texts indexed)
- Full rows JSONL: `artifacts/wave_g_curated/g0_dataset_v5/rows.jsonl` — SHA-256 **`70505100a27934ad93988f85c6f2837505546bf5d0992cab7b341dcfb7be2391`**
- Held-out JSONL: `artifacts/wave_g_curated/g0_dataset_v5/heldout.jsonl` — SHA-256 **`e6ec9b47ab8885b090a661e5773099d47f4e3d3578cb2ab65c45e12795e04d3c`** (byte-identical to v4)

### 3C. Full-Epoch (`1,200` rows) and Exact Halo `seed=42` First-Half (`600` rows, Steps `1..75`) Exposure Comparison

Simulating PyTorch/Halo 1.3.0's exact `torch.Generator().manual_seed(42)` -> `torch.randperm(1200)[:600]` sampler reproduces `G1 v4`'s actual in-run step-75 supervised tokens (`600,927`, `0.000%` error):

| Scope & Metric | `G1 v4` (Executed) | `G0 v4` (Original, `dev_math` FAIL) | **`G0 v5` (Decontaminated)** | `G0 v5` vs `G0 v4` | `G0 v5` vs `G1 v4` |
|---|---:|---:|---:|---:|---:|
| **Full epoch (`1,200` rows, `150` steps)** | | | | | |
| Total supervised tokens | `1,193,371` | `1,216,766` (`+1.960%`) | **`1,216,337`** | `-429` (`-0.035%`) | **`+22,966` (`+1.924%`, inside `<= 2.0%` tol)** |
| Total rendered tokens (`max <= 9,216`) | `1,408,338` (`max 3,625`) | `1,374,643` (`max 5,637`) | **`1,374,286`** (`max 5,637`) | `-357` (`-0.026%`) | `-34,052` (`-2.418%`) |
| Non-replay (new / math) rows & tokens | `543` (`809,849`, `67.86%`) | `543` (`833,244`, `68.48%`) | **`542` (`832,771`, `68.47%`)** | `-1` row / `-473` tok | `-1` row / `+22,922` tok (`+2.830%`) |
| Replay rows & tokens | `657` (`383,522`, `32.14%`) | `657` (`383,522`, `31.52%`) | **`658` (`383,566`, `31.53%`)** | `+1` repeat / `+44` tok | `+1` repeat / `+44` tok (`+0.011%`) |
| **First half (`600` rows, steps `1..75`, `seed=42`)** | | | | | |
| Total supervised tokens | **`600,927`** | `626,976` (`+4.335%`) | **`626,547`** | `-429` (`-0.068%`) | **`+25,620` (`+4.263%`)** |
| Non-replay rows & supervised tokens | `282` (`420,715`, `70.01%`) | `267` (`424,055`, `67.63%`) | **`266` (`423,582`, `67.61%`)** | `-1` row / `-473` tok | `-16` rows / **`+2,867` (`+0.681%`)** |
| Replay rows & supervised tokens | `318` (`180,212`, `29.99%`) | `333` (`202,921`, `32.37%`) | **`334` (`202,965`, `32.39%`)** | `+1` repeat / `+44` tok | `+16` rows / `+22,753` (`+12.626%`) |

**Explicit Residual Disclosure:** Under the pinned `seed=42` permutation, `G0 v5` preserves the exact prespecified `G0 v4` row order on `1,199/1,200` rows (`599/600` identical first-half rows), yielding `+1.924%` full-epoch total tokens (within `2.0%`), `+0.681%` first-half non-replay math tokens (improved from `+0.794%`), and `+4.263%` first-half total tokens (improved from `+4.335%`, driven by `334` vs `318` replay rows in the first half).

---

## 4. Mandatory Owner-Only Adjudication & Paste-Safe 5-Part Scoped Contamination Check (Never Executed by Agent)

### 4A. Owner-Only Local Adjudication Procedure for Flagged `G0 v4` Row (`sft20a/train_math_v4/38597/g1`)

Run locally in the owner's terminal **only** (reads `reference/datasets/splits/dev_math.jsonl` in memory, writes **zero** files, prints matched item(s) and exact word-shingle Jaccard/containment scores only to the owner's terminal — do not paste sealed prompt text back to agents):

```powershell
# Run from repo root by the owner ONLY (terminal-only inspection; writes NO files).
& {
    $ErrorActionPreference = "Stop"
    $srcHash = (Get-FileHash -LiteralPath "artifacts/wave_g_curated/g0_source_texts_v4.jsonl" -Algorithm SHA256).Hash.ToLowerInvariant()
    $refHash = (Get-FileHash -LiteralPath "reference/datasets/splits/dev_math.jsonl" -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($srcHash -ne "8e558ae6a6e81d4d7ed74e0e8d57b8b0f9b9a70e65b95a779d8b66efc61088f2") { throw "g0_source_texts_v4 SHA mismatch: $srcHash" }
    if ($refHash -ne "342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238") { throw "dev_math SHA mismatch: $refHash" }

    @'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts/edgethink")
import wave_f_pool as wave_f
import wave_g_pool as wave_g
import wave_g_sealed_check as sealed

target_id = "sft20a/train_math_v4/38597/g1"
cand = next(r for r in wave_f.read_jsonl(Path("artifacts/wave_g_curated/g0_source_texts_v4.jsonl")) if r["id"] == target_id)
cfg = wave_g.load_config()["near_duplicate"]
sw = int(cfg["shingle_words"])
idx = wave_f.GramIndex(sw)
idx.add(0, cand["texts"])
opts = {k: cfg[k] for k in ("min_jaccard", "min_containment", "min_shingles_for_containment")}

print(f"CANDIDATE ID: {target_id}")
for i, t in enumerate(cand["texts"]):
    print(f"  CAND_TEXT[{i}] ({len(wave_f.shingles(t, sw))} {sw}-shingles): {t}")
print("-" * 80)

hits = 0
for line_no, rec in enumerate(wave_f.read_jsonl(Path("reference/datasets/splits/dev_math.jsonl")), start=1):
    for ref_text in sealed._texts_of(rec):
        found = idx.match(ref_text, **opts)
        if 0 in found:
            hits += 1
            theirs = wave_f.shingles(ref_text, sw)
            print(f"MATCH #{hits} | dev_math line={line_no} | id={rec.get('id')} | level={found[0]}")
            print(f"  REF_TEXT ({len(theirs)} {sw}-shingles): {ref_text}")
            for i, ct in enumerate(cand["texts"]):
                mine = wave_f.shingles(ct, sw)
                shared = len(mine & theirs)
                jacc = shared / (len(mine) + len(theirs) - shared) if (mine or theirs) else 0.0
                cont = shared / len(mine) if len(mine) >= int(cfg["min_shingles_for_containment"]) else 0.0
                print(f"  vs CAND_TEXT[{i}]: shared={shared} jaccard={jacc:.4f} (min={cfg['min_jaccard']}) containment={cont:.4f} (min={cfg['min_containment']})")
print(f"TOTAL_MATCHES={hits}")
'@ | python -
    if ($LASTEXITCODE -ne 0) { throw "Adjudication helper failed with exit code $LASTEXITCODE" }
}
```

**Adjudication criteria:**
- **Genuine near-duplicate** (same word `"monkey"` or mathematically identical permutation problem with trivial phrasing change): `G0 v4` is disqualified; use `G0 v5` and record `1/150` `dev_math` overlap in `H3-QAT-4`'s `shortest_natural_sft` lineage disclosure.
- **Template-family false positive** (same boilerplate `"How many distinct arrangements of the letters in the word ..."` on a distinct word): **Recommended decision is STILL to adopt `G0 v5`** (conservative exclusion with zero new-text risk and zero threshold weakening), while recording the false-positive adjudication in `H3-QAT-4`'s `dev_math` audit record.

### 4B. Paste-Safe Owner-Only 5-Part Scoped Contamination Check for `G0 v5`

Wrapped in a single `& { ... }` invocation with an explicit `if ($failures.Count -gt 0 -or $passedCount -ne $allChecks.Count) { ... } else { ... }` gate so **even when pasted interactively into Windows PowerShell 5.1, a failed check can NEVER fall through to printing a `PASS:` line**:

```powershell
# Run from repo root by the owner ONLY (Windows PowerShell 5.1+).
# Agents must NEVER execute these commands or read reference/.
# Wrapped in a single & { ... } scriptblock so any failure aborts immediately without executing later lines.
& {
    $ErrorActionPreference = "Stop"

    $G0_ROWS        = "artifacts/wave_g_curated/g0_training_rows_v5.jsonl"
    $G0_MAP         = "artifacts/wave_g_curated/g0_id_text_map_v5.jsonl"
    $G0_SRC         = "artifacts/wave_g_curated/g0_source_texts_v5.jsonl"
    $G0_DS_ROWS     = "artifacts/wave_g_curated/g0_dataset_v5/rows.jsonl"
    $G0_DS_MANIFEST = "artifacts/wave_g_curated/g0_dataset_v5/manifest.json"
    $REF_DATASETS   = "reference/datasets"
    $EXPECTED_DS_SHA = "9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e"
    $EXPECTED_CANDS  = 1200
    $EXPECTED_TEXTS  = 1746

    # 1. Verify exact SHA-256 of frozen G0 v5 artifacts, reconstructed source-texts, and pinned reference files:
    $expectedHashes = [ordered]@{
        $G0_ROWS                                                    = "121016b42850709b09cb6b5820672dbb87d36c5f0bc7eb7e889d5701f2281391"
        $G0_MAP                                                     = "154275039c421f1613c093153e87f2f8e23c29454e8bde1af3af054f6c73bcec"
        $G0_SRC                                                     = "ed04f27c13371bdd49b4831349e80311049a50ad4b307cc846ded80d02020164"
        $G0_DS_ROWS                                                 = "70505100a27934ad93988f85c6f2837505546bf5d0992cab7b341dcfb7be2391"
        "$REF_DATASETS/math500/test.jsonl"                          = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
        "$REF_DATASETS/aime_2024/data/train-00000-of-00001.parquet" = "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf"
        "$REF_DATASETS/aime_2025/data/train-00000-of-00001.parquet" = "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d"
        "$REF_DATASETS/aime_2026/data/train-00000-of-00001.parquet" = "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e"
        "$REF_DATASETS/splits/dev_math.jsonl"                       = "342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238"
    }
    foreach ($entry in $expectedHashes.GetEnumerator()) {
        if (-not (Test-Path -LiteralPath $entry.Key)) { throw "Missing required file: $($entry.Key)" }
        $actual = (Get-FileHash -LiteralPath $entry.Key -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "SHA-256 mismatch for $($entry.Key): got $actual, expected $($entry.Value)" }
    }
    $dsManifest = Get-Content -LiteralPath $G0_DS_MANIFEST -Raw | ConvertFrom-Json
    if ($dsManifest.dataset_sha256 -ne $EXPECTED_DS_SHA) {
        throw "Frozen dataset_sha256 mismatch: got $($dsManifest.dataset_sha256), expected $EXPECTED_DS_SHA"
    }
    Write-Host "All 9 file SHA-256 pins and frozen G0 v5 dataset_sha256 verified."

    # 2. Run all 5 isolated owner-only contamination checks:
    $checks = @(
        @{ Name = "math500";   RefDir = "$REF_DATASETS/math500";   Out = "logs/wave_g_curated/sealed_g0_v5_math500.json";   ExpectedRefs = 500 },
        @{ Name = "aime_2024"; RefDir = "$REF_DATASETS/aime_2024"; Out = "logs/wave_g_curated/sealed_g0_v5_aime2024.json";  ExpectedRefs = 30  },
        @{ Name = "aime_2025"; RefDir = "$REF_DATASETS/aime_2025"; Out = "logs/wave_g_curated/sealed_g0_v5_aime2025.json";  ExpectedRefs = 30  },
        @{ Name = "aime_2026"; RefDir = "$REF_DATASETS/aime_2026"; Out = "logs/wave_g_curated/sealed_g0_v5_aime2026.json";  ExpectedRefs = 30  }
    )
    foreach ($c in $checks) {
        python scripts/edgethink/wave_g_sealed_check.py --candidates $G0_ROWS --source-texts $G0_SRC --reference-dir $c.RefDir --out $c.Out
        if ($LASTEXITCODE -ne 0) { throw "Checker failed on $($c.Name) with exit code $LASTEXITCODE" }
    }

    $DEV_TMP = Join-Path $env:TEMP ("edgethink_isolated_dev_math_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $DEV_TMP | Out-Null
    try {
        Copy-Item -LiteralPath "$REF_DATASETS/splits/dev_math.jsonl" -Destination (Join-Path $DEV_TMP "dev_math.jsonl") -Force
        python scripts/edgethink/wave_g_sealed_check.py --candidates $G0_ROWS --source-texts $G0_SRC --reference-dir $DEV_TMP --out "logs/wave_g_curated/sealed_g0_v5_dev_math.json"
        if ($LASTEXITCODE -ne 0) { throw "Checker failed on dev_math with exit code $LASTEXITCODE" }
    } finally {
        Remove-Item -Recurse -Force -LiteralPath $DEV_TMP -ErrorAction SilentlyContinue
    }

    # 3. Verify strict pass criteria across all 5 output reports (aggregate counts only; zero reference leakage):
    $allChecks = $checks + @(
        @{ Name = "dev_math"; Out = "logs/wave_g_curated/sealed_g0_v5_dev_math.json"; ExpectedRefs = 150 }
    )
    $failures = @()
    $passedCount = 0
    $summary = @()
    foreach ($c in $allChecks) {
        $report = Get-Content -LiteralPath $c.Out -Raw | ConvertFrom-Json
        $agg = $report.aggregate
        $outSha = (Get-FileHash -LiteralPath $c.Out -Algorithm SHA256).Hash.ToLowerInvariant()
        $overlapLevels = @("exact", "normalized", "fuzzy_13gram", "near_duplicate", "structural")
        $overlapSum = ($overlapLevels | ForEach-Object { [int]$agg.overlap_by_level.$_ } | Measure-Object -Sum).Sum
        $ok = (
            $agg.candidates -eq $EXPECTED_CANDS -and
            $agg.decided_ids -eq $EXPECTED_CANDS -and
            $agg.kept -eq $EXPECTED_CANDS -and
            $agg.excluded -eq 0 -and
            $agg.excluded_without_text -eq 0 -and
            $agg.excluded_hash -eq 0 -and
            $agg.excluded_id -eq 0 -and
            $agg.excluded_overlap -eq 0 -and
            $overlapSum -eq 0 -and
            $agg.schemas.messages -eq $EXPECTED_CANDS -and
            $agg.text_hash.absent_with_source -eq $EXPECTED_CANDS -and
            $agg.candidate_texts_indexed -eq $EXPECTED_TEXTS -and
            $agg.reference_texts_scanned -eq $c.ExpectedRefs
        )
        if ($ok) { $passedCount++ } else { $failures += $c.Name }
        $summary += [pscustomobject]@{
            Corpus       = $c.Name
            Status       = if ($ok) { "PASS" } else { "FAIL" }
            Kept         = "$($agg.kept)/$($agg.candidates)"
            Excluded     = $agg.excluded
            Overlaps     = $agg.excluded_overlap
            CandTexts    = $agg.candidate_texts_indexed
            RefsScanned  = "$($agg.reference_texts_scanned)/$($c.ExpectedRefs)"
            ReportSha256 = $outSha
        }
    }
    $summary | Format-Table Corpus, Status, Kept, Excluded, Overlaps, CandTexts, RefsScanned -AutoSize
    Write-Host "Report SHA-256 digests (untruncated):"
    foreach ($row in $summary) {
        Write-Host ("  {0,-10} {1,-4} {2}" -f $row.Corpus, $row.Status, $row.ReportSha256)
    }
    if ($failures.Count -gt 0 -or $passedCount -ne $allChecks.Count) {
        $msg = "FAIL: G0 v5 contamination clearance FAILED on: $($failures -join ', ') ($passedCount/$($allChecks.Count) passed)"
        Write-Host $msg
        throw $msg
    } else {
        Write-Host "PASS: All $($allChecks.Count) G0 v5 owner-only scoped checks cleared ($EXPECTED_CANDS/$EXPECTED_CANDS kept, $EXPECTED_TEXTS candidate texts indexed, 0 exclusions, 740/740 reference texts scanned)."
    }
}
```

**Clearance gate (`G0 v5`):** All 5 reports MUST show `1,200` candidates, `1,200` decided IDs, `1,200` kept (`0` excluded, `0` overlaps across all 5 matching methods, `0` extraction/ID/hash failures), `schemas.messages == 1200`, `text_hash.absent_with_source == 1200`, **`candidate_texts_indexed == 1746`** (`1,200` user turns + `542` unwrapped math prompts + `4` outer-whitespace raw variants), and exact reference counts (`500` MATH-500 + `30` AIME 2024 + `30` AIME 2025 + `30` AIME 2026 + `150` isolated `dev_math` = `740` scanned). **Keep `configs/edgethink/wave_g_g0_curated.yaml` disabled (`dataset_sha256: null`) until owner clearance and separate launch authorization.**

---

## 5. Prespecified Behavioral Promotion Criteria (Must Beat H3-QAT-4, Not Merely Failed G1)

G0 v4 is a **scientific causal control first** and CANNOT be promoted to flagship merely because it outperforms failed G1 v4.

- **If G0 v4 does NOT meet ALL promotion criteria below:** H3-QAT-4 remains the flagship fallback, and G0 v4's step-75 held-out loss, 710 seed-0, and `validation_160_v2` metrics are published strictly as the matched continuation control diagnosing why G1 v4 regressed.
- **Promotion gate (to enter 3-seed confirmation as a challenger to H3-QAT-4):**
  1. **Zero catastrophic retention regression on Frozen 710 seed 0** vs H3-QAT-4 (`dev_math` strict `>= 54.67%` [floor `-2.0 pp` vs `56.67%`], `IFEval` `>= 78.00%`, `MMLU-Pro` `>= 60.50%`, `BFCL` `>= 87.00%`).
  2. **Positive capability gain over H3-QAT-4:** Either (a) `validation_160_v2` overall `>= 76/160` (`+3` over H3-QAT-4 incumbent `73/160`: `24/80` math, `49/80` STEM) with neither stratum dropping `> 2`, OR (b) `dev_math` strict seed-0 `>= +3.0 pp` over H3-QAT-4 (`>= 59.67%`) with `validation_160_v2 >= 73/160`.
  3. **Held-out loss health:** Step-75 held-out loss `<=` step-0 (`0.3859`), 0 non-finite gradients, exact `verify-packed` served decoder SHA-256 parity.
  4. **3-seed confirmation (separate authorization):** If Stage D + `val160_v2` pass, confirm across seeds 0–2 (`$1.18` HF) before replacing H3-QAT-4.

---

## 6. Itemized Launch Cost & Storage Plan (Not Executed)

G1 v4's redundant `7.78 GB` bucket master has already been migrated to Modal Volume `edgethink-runs:/masters/wave_g_g1_cur1/` and deleted from the HF bucket (`68.66 GB` current bucket occupancy, `80.55 GB` total HF account). Staging G0's `7.78 GB` master peaks at `76.44 GB` bucket (`< 80.0 GB` guard) and `88.33 GB` account (`< 95.0 GB` guard).

| Stage | Hardware / Provider | Timeout / Worst-Case Cap | Expected Runtime | Expected Cost | Notes |
|---|---|---:|---:|---:|---|
| 1. G0 v4 75-step train (`--stop-at-pause`) | HF `h200` (`$5.00/h`) | `30m` = **`$2.50`** | `~18.3m` (`1,097 s`, exact G1 step-75 actual) | **`$1.52`** | Runs steps `1..75` of 150-step cosine, full screens at 0 & 75, stages `decoder_master.safetensors` |
| 2. G0 v4 deploy + `verify-packed` + 710 seed-0 + serving bench | HF `rtx-pro-6000` (`$2.75/h`) | `34m` = **`$1.56`** | `~20.2m` (`1,215 s`, exact G1 Stage C/D actual) | **`$0.93`** | Optional private repo `johannn05/edgethink-g0-cur1-packed` only if needed |
| 3. G0 v4 `validation_160_v2` (conditional on passing Stage 2 or for full causal contrast) | HF `rtx-pro-6000` (`$2.75/h`) | `14m` = **`$0.64`** | `~7.2m` (`433 s`, exact incumbent actual) | **`$0.33`** | Directly comparable to H3-QAT-4 `73/160` |
| 4. Migrate G0 master HF bucket -> Modal Volume + remove bucket copy | Modal CPU (`modal_stage_bucket.py`) | **`$0.25`** | `~1.2m` (`70 s`, exact P0.4A actual) | **`~$0.02`** | Keeps HF bucket `< 70 GB` after run |
| **Total (Full 75-step G0 + eval + archive)** | **HF + Modal** | **HF `$4.70` / Modal `$0.25`** | **~47 min** | **HF `$2.78` / Modal `$0.02`** | **Train + 710 only (skip `val160_v2` if regressed): `$2.45` expected HF** |

All artifacts remain private, H3-QAT-4 remains immutable fallback, and **zero jobs are launched** without owner 5-part contamination clearance and explicit separate authorization.

---

## 7. Stage-by-Stage Storage-Headroom Plan (Wave 1 Update)

Starting from live post-P0.4A occupancy (`hf buckets info` = `68.86 GB`, private HF repos = `11.89 GB` [`edgethink-h3-qat-4-fallback` `5.98 GB` + `edgethink-g1-cur1-packed` `5.91 GB`], total private account storage = **`80.75 GB`**, well under the `80.0 GB` bucket guard and `95.0 GB` account guard):

| Stage | Action | HF Bucket (`< 80.0 GB` guard) | Private HF Repos | Total HF Private (`< 95.0 GB` guard) | Margin Below Guards |
|---|---|---:|---:|---:|---|
| 0. Pre-launch | Verified baseline (G1 master already archived to Modal Volume & removed from bucket) | `68.86 GB` | `11.89 GB` | `80.75 GB` | `11.14 GB` bucket / `14.25 GB` account |
| 1. G0 75-step train (`--stop-at-pause`) | Stages `wave_g_23/g0_cur1/train/decoder_master.safetensors` (`+7.78 GB`) | **`76.64 GB`** | `11.89 GB` | **`88.53 GB`** | `3.36 GB` bucket / `6.47 GB` account |
| 2. G0 deploy + eval (NO `--persist-private-repo` yet!) | Reads bucket master into ephemeral `/tmp`, packs + verifies + runs 710 seed-0 (`+0.02 GB` logs/completions) | `76.66 GB` | `11.89 GB` | `88.55 GB` | `3.34 GB` bucket / `6.45 GB` account |
| 3. **Verified Modal archival BEFORE packed persistence** | Copy G0 master to Modal Volume `edgethink-runs:/masters/wave_g_g0_cur1/decoder_master.safetensors`, verify SHA-256 on Modal, delete HF bucket copy (`-7.78 GB`) | **`68.88 GB`** | `11.89 GB` | **`80.77 GB`** | **`11.12 GB` bucket / `14.23 GB` account** |
| 4. Optional private packed repo (ONLY if G0 passes screen & needs persistent Hub weights) | Persist `johannn05/edgethink-g0-cur1-packed` (`+5.91 GB`) ONLY AFTER Step 3 frees `7.78 GB` | `68.88 GB` | `17.81 GB` | **`86.69 GB`** | **`11.12 GB` bucket / `8.31 GB` account** |

**Rule:** Never pass `--persist-private-repo` while the `7.78 GB` G0 continuous master still occupies the HF bucket (`88.55 + 5.91 = 94.46 GB`, dangerously close to the `95.0 GB` guard / `~97 GB` HF hard upload refusal). Archiving the continuous master to Modal first keeps peak total HF private storage strictly `<= 88.55 GB` (`>= 6.45 GB` headroom at every stage).

**Implementation status:** `--stop-at-pause` is now implemented and CPU-tested in `scripts/edgethink/wave_g_train.py` (keeping `smoke=False`, running full step-0 and step-75 screens, capping H200 timeout at `30m` = `$2.50` worst case, staging the step-75 master, and skipping stage 2), while `configs/edgethink/wave_g_g0_curated.yaml` remains strictly disabled (`dataset_sha256: null`).
