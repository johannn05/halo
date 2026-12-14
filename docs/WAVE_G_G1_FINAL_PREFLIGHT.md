# Wave G-Curated (G1 v4) — Final Clearance, Storage Plan & Launch Verification

> **Status:** Built and preflight-verified on CPU (`\$0` spent). **PAUSED before paid execution.** Owner approved the conservative 18/20 audit, source-eligibility wording, and `\$6.25` HF campaign cap on 2026-12-08. Execution starts immediately once the owner returns actual sealed clearance on `artifacts/wave_g_curated/g1_training_rows_v4.jsonl` (prior `v3` clearance is preserved and NOT treated as automatic clearance of `v4`).

---

## 1. G1 v4 Cleanup & Verified Invariants

Removed the two conservatively flagged examples from `G1 v3` without modifying `v2`, `v3`, `audit_20.jsonl`, or prior contamination records:
- `wave_g_curated/nemotron_science_rqa/09b77513-9dce-4ea6-9eb9-e45b513fc578`
- `wave_g_curated/openr1_math/341206ea-7c61-5345-b91f-cd0a05add122`

Replaced the 2 slots with deterministic single repeats of two distinct previously cleared replay rows (preserving 1,200 rows / 150 steps; max replay multiplicity = `2`).

| Check | Verified Value | Status |
|---|---|---|
| Halo dataset dir | `artifacts/wave_g_curated/g1_dataset_v4/` | **PASS** |
| `dataset_sha256` (Arrow == JSONL == manifest) | `379954a4ad2b735338bbf782db94c15bb8b8b55f97c8deeb8fe52465619aa252` | **PASS** |
| `g1_dataset_v4/rows.jsonl` SHA-256 | `eaf423ab80ea5b3df4958d7180ca685f2313fb2daf7647d1aa3e40025f6e0c81` | **PASS** |
| Messages file (`g1_training_rows_v4.jsonl`) | `df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6` | **PASS** |
| ID-text map (`id_text_map_v4.jsonl`) | `00256548c82dd730e68322ffccc8a0365d4eae598de341cd9ae11910a09c8a9f` | **PASS** |
| Composition (1,200 rows; 150 steps; `1,193,371` sup. tok = `0.8319x` Wave D) | Math `220` (`505,143` tok, `42.33%`), Chem `242` (`242,625` tok, `20.33%`), Phys `81` (`62,081` tok, `5.20%`), Replay `657` (`654` unique + `3` distinct single repeats: `#repeat1`, `#repeat2`, `#repeat3`; `383,522` tok, `32.14%`) | **PASS** |
| Provenance, caps & Gemma-4 formatting | `0` unseen texts outside v3; `0` Baseten prose leaks; `0` quarantined NuminaMath human solutions; `543/543` native Gemma-4 clean; `1,200/1,200` `screen_rows` clean; `<= 3500` math / `<= 2500` STEM / `<= 9216` rendered | **PASS** |
| Sealed contamination gate (`v4`) | **PENDING owner-only execution** on `artifacts/wave_g_curated/g1_training_rows_v4.jsonl` | **GATE** |

---

## 2. Prespecified G0 v4 Continuation Control (Frozen Before G1 Results; Disabled)

Reconciled against `G1 v4` via `wave_g_train.py match-g0` prior to any G1 execution (`logs/wave_g_curated/g0_v4_reconciliation.json`):
- `dataset_dir`: `artifacts/wave_g_curated/g0_dataset_v4/` (Arrow == JSONL verified)
- `dataset_sha256`: `269352d4e46387a52642424ec277e9c78859cff5ac8439a6ea1ce0a91b5f3143` (**kept `null` / DISABLED in `configs/edgethink/wave_g_g0_curated.yaml`**)
- `g0_training_rows_v4.jsonl` SHA-256: `ed685ff5fc03734549237c6a065e4bf0cea984e2ce21955dfe145db4045f1023` (`1,200/1,200` `screen_rows` clean)
- `g0_id_text_map_v4.jsonl` SHA-256: `b0702dabc4d4f019e98649851196c1e14011290ed398038041178cffdbc13887`
- Exact match: `1,200` rows, `150` steps, identical `657` replay rows/multiplicities (`383,522` tok), `543` math continuation rows (`833,244` tok), `1,216,766` total supervised tokens (`+1.96% <= 2.00%` tolerance, `matched: true`, 40 bins, 60 fallbacks).
- Diff vs `G0 v2`: `528` shared continuation rows, `18` dropped, `15` new continuation rows + `3` repeated cleared replay rows -> requires separate owner-operated scoped check (`MATH-500`, `AIME 2024–2026`, isolated `dev_math.jsonl`) and explicit launch authorization; does not delay G1.

---

## 3. Live HF Storage Reconciliation & Safe Artifact Placement

Measured directly via `hf buckets ls -R` and `HfApi` on 2026-12-08 (`\$0` read-only):

| Storage Scope | Live Current | After Stage B (G1 Master) | After Stage C/D (G1 Packed -> Private Repo) | Operational Guard | Margin |
|---|---:|---:|---:|---:|---:|
| `johannn05/edgethink-runs` bucket | `68.523 GB` (`1,453` files) | `76.37 GB` (`+7.780 GB` master + logs) | `76.43 GB` (`0` packed bytes in bucket) | `< 80.0 GB` (hard `82.5 GB`) | **`3.57 GB`** |
| Private HF model repos | `5.947 GB` (`edgethink-h3-qat-4-fallback`) | `5.947 GB` | `11.894 GB` (`+5.947 GB` `edgethink-g1-cur1-packed`) | — | — |
| **Account-wide private storage** | **`74.470 GB`** | **`82.32 GB`** | **`88.32 GB`** | **`< 95.0 GB`** | **`6.68 GB`** |

- Intermediate Stage B `checkpoint-75` (`~32 GB`) remains strictly on ephemeral container `/tmp/wave_g/run` and is deleted immediately after Stage 2 resume (`wave_g_train.py:1027`).
- Stage C/D persists the verified packed `h3_qat_ple_int4` checkpoint + `SHA256SUMS` to private HF model repository `johannn05/edgethink-g1-cur1-packed` (`private=True` enforced before upload) via `--persist-private-repo` AFTER `verify-packed` passes, running in a background thread during `probe`/`eval`/`bench` and joining in `before_cleanup` before `/tmp/wave_c/h3_qat_ple_int4` removal. Both unique representations (continuous master in bucket + packed checkpoint in private HF repo) are preserved safely even if Stage E is skipped.

---

## 4. Authorized G1 v4 Campaign Plan & Cost Accounting (`\$6.25` HF Max Cap)

Hourly rates: HF H200 = `\$5.00/h`, HF RTX PRO 6000 = `\$2.75/h`. `$0` Modal, `$0` Baseten, `$0` personal.

| Stage | Provider / GPU | Script & Target | Expected Time | Expected HF Cost | Timeout / Script Cap | Worst-Case HF Cost |
|---|---|---|---:|---:|---:|---:|
| **A.** Incumbent `validation_160_v2` | HF RTX PRO 6000 | `wave_g_val_eval.py plan --arm incumbent` | `640 s` | **\$0.49** | `14m` (`\$0.75`) | **\$0.64** |
| **B.** G1 v4 training (`150` steps, `0.8319x` Wave D) | HF H200 | `wave_g_train.py submit --recipe wave_g_g1_curated.yaml` | `1,408 s`–`1,542 s` | **\$1.96–\$2.14** | `40m` (`\$4.00`) | **\$3.33** |
| **C/D.** G1 v4 export + `verify-packed` + private repo upload + probe + frozen 710 seed 0 + serving bench | HF RTX PRO 6000 | `wave_g_train.py deploy --recipe wave_g_g1_curated.yaml --persist-private-repo johannn05/edgethink-g1-cur1-packed` | `1,165 s` | **\$0.89** | `35m` (`\$2.00`) | **\$1.60** |
| **E.** G1 v4 `validation_160_v2` (skip if G1 definitively fails Stage D) | HF RTX PRO 6000 | `wave_g_val_eval.py plan --recipe wave_g_g1_curated.yaml` | `640 s` | **\$0.49** | `14m` (`\$0.75`) | **\$0.64** |
| **Total Authorized Campaign** | **HF Jobs** | **Sequential Stages A -> E** | `~64–67 min` | **\$3.83–\$4.01** | — | **\$6.21 <= \$6.25** |

*(Note: `--spent-dollars` on each script enforces that script's own per-workstream cap — pass `0.0` for the first run of each distinct workstream — while actual settled spend + conservative pending charges across all stages are reconciled from live HF job logs/billing before every launch against the `\$6.25` cumulative campaign ceiling.)*

---

## 5. Owner-Only Contamination Check Commands (Run Locally by Owner)

### 5.1 Mandatory Final Sealed Check for G1 v4 (Required Before Paid Execution)
```powershell
python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g1_training_rows_v4.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g1_training_rows_v4.json
```

### 5.2 Optional Scoped Check for Prespecified G0 v4 (Does Not Delay G1)
```powershell
$cand = 'artifacts/wave_g_curated/g0_training_rows_v4.jsonl'
foreach ($c in 'math500','aime_2024','aime_2025','aime_2026') {
  python scripts/edgethink/wave_g_sealed_check.py --candidates $cand --reference-dir "reference/datasets/$c" --out "logs/wave_g_curated/sealed_g0_v4_$c.json"
  if ($LASTEXITCODE -ne 0) { throw "Failed on $c" }
}
$tmpDev = Join-Path $env:TEMP 'edgethink_g0_v4_dev_math_only'
Remove-Item -Recurse -Force $tmpDev -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $tmpDev | Out-Null
Copy-Item 'reference/datasets/splits/dev_math.jsonl' $tmpDev
python scripts/edgethink/wave_g_sealed_check.py --candidates $cand --reference-dir $tmpDev --out 'logs/wave_g_curated/sealed_g0_v4_dev_math.json'
$rc = $LASTEXITCODE
Remove-Item -Recurse -Force $tmpDev
if ($rc -ne 0) { throw 'Failed on dev_math' }
```
