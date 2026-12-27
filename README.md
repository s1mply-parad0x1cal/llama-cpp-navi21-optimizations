# AMD RDNA 2 (`gfx1030` / Navi 21) ROCm/HIP Optimizations for `llama.cpp`

Targeted `ggml-cuda` (ROCm/HIP) kernel optimizations for AMD **RDNA 2 (`gfx1030` / Navi 21)** GPUs (tested on Radeon RX 6900 XT `16 GiB` GDDR6 @ `512 GB/s`, `80` CUs / `40` WGPs, `128 MB` Infinity Cache, `ROCm 7.2`), forward-ported and re-tuned onto current upstream `llama.cpp` **`b13665` (`868803eb5`) -> `8e0a273e3`** (historical `ee46715` / `b12927` Phase 5 datasets also preserved). On `b13665`, the 8-commit stack delivers up to **`+35.5%`** short-prompt `pp32` / **`+32.0%`** `pp8@d4k` MoE & dense gains (`gpt-oss-20b-MXFP4`, `LFM2.5-24B-A2B`, `MiniCPM5-15B-A2.5B`, `Mellum2.1-12B-A2.5B`, `Qwen3-8B`), **`+1.3%..+2.6%`** single-token `tg128` decode uplift on `Q8_0` / `MXFP4`, and **`+25.1%..+37.2%`** `Gated-DeltaNet` decode speedup (`+7.8%..+12.7%` low-head prefill) with **zero non-Wave32 kernels and zero spills/scratch across all target kernel families** (`10,304` kernels audited across `163` HSACOs; **`25,551 / 25,551`** `test-backend-ops` pass on `ROCm0`; `Mean KLD = 0.000000` with `100.000%` top-p parity on `f16` KV).

All changes are confined strictly to `ggml/src/ggml-cuda/` (`8` commits, `18` files, `+2,143 / -324` lines on `868803eb5`) and gated to AMD RDNA 2 (`defined(RDNA2)` / `GGML_CUDA_CC_IS_RDNA2(cc)`), leaving RDNA 3/4, NVIDIA CUDA (validated in unified `CUDA sm_61 + Vulkan + CPU` builds), Vulkan, and CPU backends untouched.

> **Which patches to apply:** Use the current **`b13665` (`8e0a273` on `868803eb5`)** patches in [`patches/`](./patches/) — either the 8-commit `git am` series (`0001-*.patch`..`0008-*.patch`) **or** the single combined diff (`combined-gfx1030-868803e-to-8e0a273.patch`), **not both**. Superseded `ee46715` patches (including `Qwen3.5` GDN/SSM_CONV fusions and `Q8_1` scratch epilogues now upstreamed in `b13665`) have been removed. See [`benchmarks/b13665_rebase_868803eb.md`](./benchmarks/b13665_rebase_868803eb.md) for the current `b13665` dataset and [`benchmarks/phase5_comparison.md`](./benchmarks/phase5_comparison.md) for historical `ee46715` results.

---

## Supported Hardware

| Status | Architecture / GPUs | Notes |
|---|---|---|
| **Supported (`gfx1030`)** | Radeon RX 6800, RX 6800 XT, RX 6900 XT, RX 6950 XT, Radeon PRO W6800, Radeon PRO V620 | Primary validated `Navi 21` target (`80` CUs / `40` WGPs, `64 KiB` LDS/CU, `128 MB` MALL, Wave32 DPP, `v_dot4_i32_i8`, `v_dot8_u32_u4`, `v_dot2_f32_f16`, `s_bcnt1_i32_b32`) |
| **ISA-Compatible (`gfx1031` / `gfx1032`)** | RX 6700 / 6700 XT / 6750 XT (`gfx1031`, Navi 22), RX 6600 / 6600 XT / 6650 XT (`gfx1032`, Navi 23) | Shares RDNA 2 `GGML_CUDA_CC_IS_RDNA2` Wave32 ISA; compile with matching `-DGPU_TARGETS=gfx1031` or `gfx1032` (smaller WGP/MALL/VRAM budget; not physically validated here) |
| **Not targeted (`gfx1010`)** | RX 5600 / 5700 XT (`RDNA 1`) | RDNA 1 lacks `v_dot4_i32_i8` and `v_dot8_u32_u4`; remains on upstream `RDNA1` paths |
| **Other HIP / CUDA / Vulkan / CPU** | RDNA 3/4 (`gfx1100+`, `gfx1200+`), CDNA, NVIDIA CUDA, Mesa RADV Vulkan, CPU | Unchanged (`GGML_CUDA_CC_IS_RDNA2` guarded) |

---

## Headline Results (RX 6900 XT `16 GiB`)

### 0. Current `b13665` (`868803eb5` -> `8e0a273e3`, 6-Model Suite + `GATED_DELTA_NET`)

Matched `llama-bench` (`-ngl 99 -fa 1 -r 3`) and `test-backend-ops perf` (`ROCm0`) vs clean upstream `b13665` (`868803eb5`). Full 44-row dataset, Gate A spill audit, and upstream reconciliation in [`benchmarks/b13665_rebase_868803eb.md`](./benchmarks/b13665_rebase_868803eb.md):

| Model / KV | Key Workloads | Base `b13665` (t/s) | Opt `8e0a273` (t/s) | Delta |
|---|---|---:|---:|---:|
| `gpt-oss-20b-MXFP4` (`q8_0`) | `pp32` / `tg128` | `726.09` / `129.72` | `983.51` / `131.49` | **`+35.5%`** / **`+1.4%`** |
| `LFM2.5-24B-A2B-Q4_K_M` (`q8_0`) | `pp32` / `pp8@d4k` / `pp512` | `749.63` / `347.58` / `4208.87` | `1010.27` / `458.90` / `4192.11` | **`+34.8%`** / **`+32.0%`** / `-0.4%` |
| `MiniCPM5-15B-A2.5B-Q4_K_M` (`q8_0`) | `pp32` / `pp512` / `tg128` | `738.74` / `3661.22` / `141.41` | `914.71` / `3659.02` / `140.28` | **`+23.8%`** / `-0.1%` / `-0.8%` |
| `Mellum2.1-12B-A2.5B-Q6_K` (`q8_0`) | `pp32` / `pp8@d4k` / `pp512` / `tg128` | `850.19` / `445.66` / `3325.44` / `133.36` | `1051.00` / `481.35` / `3334.03` / `133.44` | **`+23.6%`** / **`+8.0%`** / `+0.3%` / `+0.1%` |
| `Qwen3-8B-Q8_0` (`f16`) | `pp16` / `pp32` / `tg128` / `tg128@d8k` | `494.26` / `908.78` / `52.94` / `45.45` | `594.44` / `969.52` / `54.07` / `46.63` | **`+20.3%`** / **`+6.7%`** / **`+2.1%`** / **`+2.6%`** |
| `Qwen3-8B-Q8_0` (`q8_0` / `q4_0`) | `pp32` / `tg128` / `tg128@d8k` | `867.5` / `51.4` / `47.4–48.2` | `949.0` / `52.4` / `48.3–48.9` | **`+8.9%..+9.4%`** / **`+1.7%..+1.9%`** / **`+1.3%..+2.0%`** |
| `Gemma-4-12B-Q6_K_XL` (`q8_0`) | `pp32` / `pp8@d4k` / `tg128@d4k` | `545.03` / `214.28` / `36.35` | `559.55` / `214.84` / `36.27` | **`+2.7%`** / `+0.3%` / `-0.2%` |
| `GATED_DELTA_NET` (`perf`, `S_v=128`) | `n_tok=1` (`H=16,32`) / `n_tok=2` / `H=4` prefill | `6.4–10.9 us` / `9.1 us` / `19–2622 us` | `4.7–8.7 us` / `7.6 us` / `17–2396 us` | **`+25.1%..+37.2%`** / **`+19.8%`** / **`+7.8%..+12.7%`** |

### 1. Historical `ee46715` (`b12927` -> `4e7c7f2`) `Qwen3.5-9B-MTP` & `27B-MTP` Dataset

Baseline: upstream `llama.cpp` `ee46715` (`Release`, `-DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_ROCM_NO_VMM=ON`) plus frozen Mesa RADV (`Vulkan0`, `ee46715`) reference.
Full 72-row, short-prompt, `F16` KV, `rocprofv3`, and VRAM datasets preserved in [`benchmarks/phase5_comparison.md`](./benchmarks/phase5_comparison.md) and [`benchmarks/RESULTS_LEDGER.md`](./benchmarks/RESULTS_LEDGER.md).

#### 1a. Isolated Kernel & Verification Step Throughput (`llama-bench`, `r=3`, `-fa 1`)

Values shown as `Stock P0 HIP -> Patched P5 HIP (P5 vs P0 HIP | P5 HIP vs Mesa RADV)`:

| Workload | KV Cache | `9B UD-Q4_K_XL` | `9B UD-IQ3_XXS` | `27B UD-IQ3_XXS` |
|---|---|---:|---:|---:|
| `tg=128` (`d=0`) | `q8_0/q8_0` | `65.92 -> 70.25` (`+6.6%` \| `0.962x`) | `83.91 -> 94.11` (**`+12.2%`** \| `0.982x`) | `30.69 -> 32.81` (`+6.9%` \| `0.982x`) |
| `tg=128` (`d=16384`) | `q8_0/q8_0` | `62.37 -> 66.56` (`+6.7%` \| `0.981x`) | `79.11 -> 85.74` (`+8.4%` \| `0.989x`) | `28.59 -> 29.48` (`+3.1%` \| `0.953x`) |
| `tg=128` (`d=0`) | `q4_0/q4_0` | `65.87 -> 71.15` (`+8.0%` \| **`1.000x`**) | `84.15 -> 93.01` (**`+10.5%`** \| `0.974x`) | `30.68 -> 32.22` (`+5.0%` \| `0.987x`) |
| `tg=128` (`d=16384`) | `q4_0/q4_0` | `62.99 -> 68.05` (`+8.0%` \| **`1.006x`**) | `80.51 -> 88.77` (**`+10.2%`** \| **`1.019x`**) | `29.16 -> 30.81` (`+5.7%` \| `0.993x`) |
| `pp=2` (`d=8192`) | `q8_0/q8_0` | `99.71 -> 112.50` (**`+12.8%`** \| `1.559x`) | `113.15 -> 140.21` (**`+23.9%`** \| **`2.021x`**) | `46.87 -> 52.74` (**`+12.5%`** \| `1.342x`) |
| `pp=4` (`d=8192`) | `q8_0/q8_0` | `192.10 -> 229.13` (**`+19.3%`** \| `1.684x`) | `220.06 -> 281.68` (**`+28.0%`** \| **`2.147x`**) | `78.75 -> 104.92` (**`+33.2%`** \| `1.596x`) |
| `pp=8` (`d=8192`) | `q8_0/q8_0` | `283.26 -> 347.39` (**`+22.6%`** \| `1.824x`) | `310.91 -> 459.77` (**`+47.9%`** \| **`2.227x`**) | `105.65 -> 161.14` (**`+52.5%`** \| `1.795x`) |
| `pp=4` (`d=16384`) | `q4_0/q4_0` | `182.08 -> 226.82` (**`+24.6%`** \| `1.786x`) | `214.79 -> 278.10` (**`+29.5%`** \| **`2.283x`**) | `75.63 -> 97.62` (**`+29.1%`** \| `1.547x`) |
| `pp=8` (`d=16384`) | `q4_0/q4_0` | `270.75 -> 340.85` (**`+25.9%`** \| `1.511x`) | `305.74 -> 442.56` (**`+44.8%`** \| **`2.177x`**) | `101.62 -> 152.38` (**`+49.9%`** \| `1.788x`) |
| `pp=16` (`d=0`, vs P4 / RADV) | `q8_0/q8_0` | `626.13` (`+34.7%` P4 \| **`2.265x`** RADV) | `629.68` (`+34.6%` P4 \| **`1.907x`** RADV) | `223.99` (`+34.3%` P4 \| **`2.011x`** RADV) |
| `pp=512` (`d=0`) | `q8_0/q8_0` | `1634.35 -> 1656.87` (`+1.4%` \| `1.031x`) | `1951.65 -> 2004.62` (`+2.7%` \| `1.401x`) | `585.44 -> 604.19` (`+3.2%` \| `1.427x`) |

*(Direct `F16/F16` KV verification on `9B UD-Q4_K_XL` at `d=8192`: `pp1` `57.45 -> 61.09` `+6.3%`, `pp4` `204.58 -> 242.13` `+18.4%`, `pp8` `296.66 -> 362.55` **`+22.2%`**, `tg64` `65.23 -> 69.65` `+6.8%`.)*

### 2. End-to-End `llama-server` (`draft-mtp`) Throughput vs. Request Latency (`r=1`, `cache_prompt: false`)

Selected single-request server timings contrasting post-prefill generation (`tg tok/s`, acceptance %) against total HTTP request wall time (`wall_s`, all 15 rows in [`benchmarks/phase5_comparison.md`](./benchmarks/phase5_comparison.md)):

| Model (`draft-mtp`) | Case (`pp_n` / `tg_n`) | P0 HIP `tg` (Accept) | P5 HIP `tg` (Accept) | `tg` vs P0 / RADV | P0 -> P5 Wall (RADV) | Wall Speedup | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| `27B UD-IQ3_XXS` (`n=3`) | `short_temp07` (`70` / `256`) | `43.71 (52.4%)` | `56.92 (56.0%)` | **`1.302x`** / **`1.276x`** | `6.03s -> 4.67s` (`6.05s`) | **`1.290x`** (`+29.0%`) | `diff(sampling)` |
| `27B UD-IQ3_XXS` (`n=3`) | `ctx4k_greedy` (`6775` / `192`) | `44.25 (56.7%)` | `55.56 (58.5%)` | **`1.256x`** / `1.071x` | `16.92s -> 15.62s` (`21.57s`) | **`1.083x`** (`+8.3%`) | `DIFF!` |
| `27B UD-IQ3_XXS` (`n=2`) | `ctx4k_greedy` (`6775` / `192`) | `48.15 (67.7%)` | `53.67 (68.3%)` | **`1.115x`** / `1.054x` | `16.66s -> 15.80s` (`21.89s`) | **`1.054x`** (`+5.4%`) | `DIFF!` |
| `9B UD-IQ3_XXS` (`n=2`) | `ctx4k_greedy` (`6775` / `192`) | `105.70 (60.5%)` | `123.66 (66.9%)` | **`1.170x`** / `1.050x` | `5.78s -> 5.36s` (`7.17s`) | **`1.080x`** (`+8.0%`) | `DIFF!` |
| `9B UD-Q4_K_XL` (`n=3`) | `ctx4k_greedy` (`6775` / `192`) | `95.18 (60.9%)` | `108.31 (61.5%)` | **`1.138x`** / `1.088x` | `6.54s -> 6.29s` (`6.88s`) | **`1.040x`** (`+4.0%`) | `DIFF!` |
| `9B UD-Q4_K_XL` (`n=2`) | `short_greedy` (`70` / `256`) | `90.65 (56.7%)` | `99.84 (58.5%)` | **`1.101x`** / `1.005x` | `2.89s -> 2.81s` (`2.68s`) | `1.028x` (`+2.8%`) | `DIFF!` |
| `9B UD-IQ3_XXS` (`n=2`) | `short_greedy` (`70` / `256`) | `114.36 (60.4%)` | `112.57 (49.8%)` | `0.984x` / `0.978x` | `2.30s -> 2.50s` (`2.35s`) | `0.919x` (`-8.1%`) | `DIFF!` |

### Important Scope & Interpretation Caveats

- **Verification microbatch vs. full HTTP wall time:** The `+12.5%..+52.5%` headline numbers are isolated `llama-bench` verification steps (`pp=2..8`). On uncached single-request `llama-server` calls with `6,775` prompt tokens (`ctx4k_greedy`), uncached prefill accounts for the majority of request latency, so a `+17.0%` (`9B`) to `+25.6%` (`27B`) `tg` gain yields `+4.0%` to `+8.3%` full-request wall speedup over stock HIP (and up to `1.38x` faster total wall time than RADV Vulkan). Multi-turn sessions with warm KV prefix reuse realize the full decode and verification speedup.
- **Cold first-request server warmup (`short_greedy` vs `short_temp07`):** Because the server harness starts with `--no-warmup`, `short_greedy` (`pp=70`) pays initial `n_t > 32` graph reallocation plus first `rocBLAS` Tensile init (`270.6..297.2 tok/s` on 9B vs immediate warm `short_temp07` `pp=70` at `868.8..1035.7 tok/s`), explaining why `short_greedy` wall times look slightly heavier despite faster `tg`.
- **Teacher-forced KLD parity vs. greedy `DIFF!` acceptance variance:** `test-backend-ops` (`7/7` ops: `4466` FA, `2845` MUL_MAT, `1099` MUL_MAT_ID, `121` RMS_NORM, `241` SOFT_MAX, `94` GDN, `75` SSM_CONV) passed `100%`, and 6-chunk WikiText-2 KLD measured **`Mean KLD = 0.000000`** (`Same top p = 100.000%` on both `9b_q4kxl ub=512` and `q4_0 ub=4`), while `9b_iq3xxs` (`8.0638`) and `27b_iq3xxs` (`6.7556`) matched Phase 0 PPL identically. Even so, multi-warp reduction reordering nudges borderline logits so greedy server trajectories diverge (`DIFF!`), causing `9b_iq3xxs mtp2 short_greedy` to dip `-10.6` pp in draft acceptance (`0.984x tg`) while improving `+6.4` pp on `ctx4k_greedy` (`1.170x tg`).
- **Remaining pure-`q8_0` decode margin vs. Mesa RADV:** Patched HIP matches or beats RADV on `9B q4_0` decode (`1.000x..1.006x`) and `9B IQ3_XXS q4_0` at `8k/16k` (`1.008x..1.019x`), while pure `q8_0` single-token `tg128` sits within `0.953x..0.989x` (`1.1%..4.7%` of RADV), balanced by HIP's `1.34x..2.28x` advantage on verification batches and `1.03x..1.44x` on prefill.

---

## What Changed (8 Atomic Patches on `b13665` / `868803eb5`)

1. **`patches/0001` (`MMVQ_PARAMETERS_RDNA2`):** Tunes `B=1` simple/non-K types (`Q4_0..Q5_1`, `Q8_0`, `MXFP4`, `NVFP4`) to `nwarps=2/4, rpb=2` with RDNA2 `halve_iters` factor `6`, while preserving upstream `#34732`'s optimal `nwarps=1, rpb=1` (`B=1` K-quants) and `nwarps=1, rpb=2` (`B=2..8`).
2. **`patches/0002` (Wave32 DPP / `v_permlanex16_b32` / `v_pk_max_f16`):** Lowers RDNA Wave32 reductions to native DPP `update_dpp`, `v_permlanex16_b32`, and `v_pk_max_f16` while preserving upstream `#32867` `row_mask`/`mask_fallback_is_x`.
3. **`patches/0003` (`flash_attn_ext_rdna2` + `v_dot8_u32_u4` + `F16` KV):** Adds Wave32-native `flash_attn_ext_rdna2` (`fattn-rdna2.cuh`, `D in {64, 128, 256}`, `Q8_0`/`Q4_0`/`Q4_1`/`F16` KV, hardware `v_dot8_u32_u4`, `DECL_FATTN_MASK(3)`), gated to `K->ne[1] >= 512 && Q->ne[1] <= 2` (`fattn-vec` handles short KV and `Q8_0` `B=1`; `flash_attn_tile` handles `B >= 4`).
4. **`patches/0004` (Bit-Parallel IQ & LDS LUTs):** Adds carry-free `ggml_cuda_iq_negate4` (`v_xad_u32` + `v_perm_b32`) and `s_bcnt1_i32_b32` sign unpacking (`IQ2_XXS`/`IQ3_XXS`/`IQ3_S`), `B >= 2` LDS IQ LUTs, and `B=1` `Gate+Up` `IQ3_XXS` hoisting, preserving upstream `#35243`/`#35307` `ggml_hip_perm` `IQ2_XS`/`IQ2_S` and `#34122` `[TAG_CONVERT_SCRATCH]`.
5. **`patches/0005` (Zero-Scratch / Zero-Spill RDNA2 FlashAttention):** Eliminates all `385` `flash_attn_tile`/`flash_attn_ext_vec` spill/scratch kernels on `b13665` (including `#31234` `Q4_0`/`Q8_0` tile spills up to `1,000B`), routes quantized RDNA2 `D=128` to `cols_per_block=32` (`256, 3, 64, 64`) and `D=256` to `cols_per_block=16` (`256, 5, 32, 128`), and tunes `fattn-vec` `nthreads_KQ_q`.
6. **`patches/0006` (Zero-Spill RDNA2 MMQ & Dead-Stub Trap Guards):** Tunes `J=8,16 -> (128, 2, 32)` (`+20%..+35%` `pp16`/`pp32`), keeps upstream `#35431` spill-free `Q4_K`/`Q5_K`/`Q6_K` `J=32..48 I=128` (with `Q6_K J=24` at `I=64`), and traps dead HIP `NO_DEVICE_CODE` stubs across `mmq`, `mmq-few`, and `gated-delta-net-mma` (`1,425 -> 0`).
7. **`patches/0007` (Thin `F32`/`F16`/`BF16` `mmvf` Routing):** Adds Z-tiled `col_blocks_in_z` and routes RDNA2 thin matrices (`B <= 64`, `nrows <= 128`) to `mmvf` (supporting `b13665` `T_dst`/`BF16`).
8. **`patches/0008` (`float4` Wave32 `Gated-DeltaNet` + 80-CU Launch):** Adds coalesced single-column `float4` `S_v=128` Wave32 layout and `2 * nsm` CU occupancy on top of upstream's `prologue`/`replay` kernel, gated to `n_tokens <= 4 || H * n_seqs * (S_v / 16) < 2 * nsm` (`+25%..+37%` decode, `+8%..+13%` `H=4` prefill, zero prefill regression).

*Upstreamed in `b13665` (dropped from prior 14-patch `ee46715` stack):* `Qwen3.5` `ssm_conv_state` & GDN prologue fusion (`#33868`/`#34386`/`#34787`), `RMS_NORM -> MUL` `Q8_1` scratch (`#34122`), and `Q2_K`/`Q4_0`/`Q4_1`/`IQ2_XS`/`IQ2_S` MMQ SRAM layouts (`#35431`/`#35103`/`#35243`).

### Key Negative Findings (Preserved in [`docs/TECHNICAL_DOSSIER.md`](./docs/TECHNICAL_DOSSIER.md))

- **Do not use `__builtin_nontemporal_load` (`slc=1`) on `MMVQ` weights:** Bypasses `L2`/`MALL` multi-warp reuse and drops `tg128` by `-10%..-22%`.
- **Do not enable `MMVQ` `Gate+Up` activation fusion above `B = 1`:** `FUSE_MAX_NCOLS = 8` inflates VGPRs (`101 -> 175`) and slows `pp8` `-30%..-37%`.
- **Do not use signed `v_dot8_i32_i4` (`sdot8`) or per-loop `udot8` inside `MMVQ`/`MMQ`:** Signed `Q` clamping breaches KLD (`0.001653`), and `K`-loop `sw` tracking doubles `s_waitcnt` (`pp16..32` `-13.3%..-17.5%`).
- **Keep chronological causal order in `ssm_conv`:** Adding `x_new` before `hist[0..k1-1]` shifts `q4_0 ub=4` `Mean KLD` to `0.001784`; chronological accumulation restores `-0.000000`.
- **Keep `GGML_CUDA_GRAPH_CHUNK_SIZE = 512`:** `1024` and `0` slowed `9b_mtp2_server` in Phase 5 A/B tests.

---

## Option A: Agent-Driven Adoption (Recommended)

Use [`AGENT_ADOPT_PROMPT.md`](./AGENT_ADOPT_PROMPT.md) to have a coding agent:
1. Inspect your live `llama.cpp` checkout, build flags, ROCm GPU capabilities, and service configuration read-only,
2. Apply `./patches/0001..0008-*.patch` cleanly inside an isolated git worktree (`git am -3`),
3. Build with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON`, run [`scripts/audit_hip_resources.py`](./scripts/audit_hip_resources.py) (`0` spills on target families), and run `test-backend-ops`,
4. Run matched baseline-vs-patched benchmarks via [`scripts/bench_ab.sh`](./scripts/bench_ab.sh) + [`scripts/parse_results.py`](./scripts/parse_results.py) and `llama-perplexity`, and
5. **Ask your explicit confirmation** before staging a side-by-side cutover with 1-line rollback.

---

## Option B: Manual Worktree Apply, Build & Benchmark

```bash
# 1. Create a clean isolated worktree on upstream llama.cpp (b13665 / 868803eb5 recommended)
git -C /path/to/llama.cpp worktree add -b gfx1030-opt /path/to/worktree 868803eb5
git -C /path/to/worktree am -3 /path/to/llama-cpp-navi21-optimizations/patches/00*.patch

# 2. Build Release for gfx1030 (optional ccache + opt-in VERBOSE_REG_ANALYSIS=1)
CACHE_ARGS=()
if command -v ccache >/dev/null 2>&1; then
  CACHE_ARGS+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
fi
HIP_FLAG_ARGS=()
if [ "${VERBOSE_REG_ANALYSIS:-0}" = "1" ]; then
  HIP_FLAG_ARGS+=(-DCMAKE_HIP_FLAGS=-Rpass-analysis=kernel-resource-usage)
fi
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S /path/to/worktree -B /path/to/worktree/build-gfx1030 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 \
  -DGGML_HIP_NO_VMM=ON -DGGML_CUDA_COMPRESSION_MODE=size \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q4_1-q4_1;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON \
  "${CACHE_ARGS[@]}" "${HIP_FLAG_ARGS[@]}"
cmake --build /path/to/worktree/build-gfx1030 -j"$(nproc)" --target llama-bench llama-server llama-perplexity test-backend-ops

# 3. Audit Wave32 / zero-spill telemetry & run HIP backend unit tests
./scripts/audit_hip_resources.py /path/to/worktree/build-gfx1030/bin/libggml-hip.so \
  --out-json gate_a.json --out-md gate_a.md --arch gfx1030
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES="" \
  /path/to/worktree/build-gfx1030/bin/test-backend-ops test -b ROCm0 \
  -o FLASH_ATTN_EXT,MUL_MAT,MUL_MAT_ID,RMS_NORM,SOFT_MAX,GATED_DELTA_NET,SSM_CONV

# 4. Run A/B benchmarks on any GGUF model (or preset 9b_q4kxl / 9b_iq3xxs / 27b_iq3xxs under MODEL_DIR)
./scripts/bench_ab.sh hip /path/to/baseline-build baseline "/path/to/your-model.gguf" quick
./scripts/bench_ab.sh hip /path/to/worktree/build-gfx1030 gfx1030 "/path/to/your-model.gguf" quick
./scripts/parse_results.py baseline gfx1030
```

Optional environment overrides for `scripts/bench_ab.sh`: `HIP_DEV=0`, `VK_DEV=0`, `DEVICE_NAME=ROCm0`, `THREADS=8`, `PORT=18299`, `REPS=3`, `MODEL_DIR=~/ai_models`, `DRM_CARD=/sys/class/drm/card*/device`, `MAX_IDLE_VRAM_MIB=3584`, `MAX_JUNCTION_C=85`, `RUN_MTP=auto|0|1`, `SERVER_WARMUP=0|1`, `LLAMA_SWAP_URL=http://127.0.0.1:<port>`, `ALLOW_SWAP_UNLOAD=0|1`, `OUT_DIR=...`.

With the default `SERVER_WARMUP=0`, `short_greedy` is the first completion after each server launch in both `quick` and `full`. Set `SERVER_WARMUP=1` on both builds to send a preliminary `Say ok.` completion for a warmed-runtime comparison. Prompt caching stays disabled in either mode.

`scripts/bench_ab.sh` is **read-only and fail-closed by default**: when `LLAMA_SWAP_URL` is set, it runs a read-only `GET /running` check and aborts if the router is unreachable or any model is active (`ALLOW_SWAP_UNLOAD=0`), alongside `amd-smi` process and sysfs VRAM/thermal guards. Only set `ALLOW_SWAP_UNLOAD=1` if you explicitly want the harness to evict loaded router models before benchmarking.

---

## Relationship to Other RDNA / Navi 21 Projects (`sixvolts/llama-navi21-furnace` & `stew675/llama-cpp-rdna-boosts`)

If you are evaluating existing AMD HIP / Navi 21 branches for `llama.cpp`, these repositories occupy **distinct architectural scopes** rather than simple duplicates:

| Dimension | [`sixvolts/llama-navi21-furnace`](https://github.com/sixvolts/llama-navi21-furnace) | [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) | `llama-cpp-navi21-optimizations` (This Repo) |
|---|---|---|---|
| **Scope & Footprint** | Full fork (`136` files across `src/llama-graph.cpp`, `common/speculative.cpp`, `src/models/*`, `ggml-cuda`, `deploy/`) | Broad RDNA3/3.5/4 multi-block HIP fork (`~700+` files across `ggml` core, scheduler, `moe-expert-cache`, loader, server, Apache-2.0 `libr4d` GDN ports) | **Minimal `ggml-cuda`-only patch stack** (`8` commits on `b13665`, `18` files, `+2,143 / -324` lines, pure MIT; zero core/model/server diffs) |
| **Primary Hardware Target** | Datacenter `32 GB` Radeon PRO V620 (single & 4x V620 servers, `Swift-1.5-Qwen3.8-27B`, `Inkling-2-Mini`, `Qwen4-35B-A3B`) | `RDNA 4` (`gfx1201`), `RDNA 3.5` (`gfx1151`), `RDNA 3` (`gfx1100`); `gfx1030` explicitly marked *"best-effort: not a supported target... informational, never a delivery gate"* | **Consumer `16 GiB` RX 6900 XT (`gfx1030`)**, tuned & gated directly against both stock HIP and **Mesa RADV Vulkan** |
| **Small-Batch FlashAttention (`B = 1..8`)** | Keeps `fattn-vec` near stock (`+2/-1`); fixes HIP's broken `max_blocks_per_sm` occupancy calculation inside `flash_attn_tile` (`+217/-42`) and reads `Q` from global memory while converting quantized KV tiles to `FP16` | Centers verify/prefill FA on RDNA 3/4 WMMA and `fattn-tile` re-tuning, folding in selected RDNA2 `fattn-tile` guards | Dedicated Wave32-native **`flash_attn_ext_rdna2`** (`806` lines) holding raw `Q8_0`/`Q4_0`/`Q4_1` & `F16` KV in LDS with **`0 B` FP16 staging**, using `v_dot4_i32_i8`, lossless **`v_dot8_u32_u4`** (`Q4_0`/`Q4_1`), and `v_dot2_f32_f16` |
| **`IQ3_XXS` & Consumer `16 GiB` Tuning** | Minimal `IQ3_XXS` vector changes (`vecdotq.cuh` `+23/-9`, `mmq-config-rdna2.cuh` `+11/-11`) | Focuses vector/WMMA verify tuning on `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` on RDNA 3/4 | Extensive `IQ3_XXS`/`IQ2`/`IQ3_S` optimization: carry-free **`v_xad_u32` + `v_perm_b32`** sign negation (`s_bcnt1_i32_b32`), `B >= 2` LDS LUT staging, `B = 1` `Gate+Up` IQ hoisting (`+12.2%` `tg`, `2.02x..2.28x` RADV on `pp2..8`), fitting `27B` + `16k` ctx cleanly in `16 GiB` |
| **Wave32 Intrinsics & `Qwen3.5` Fusion** | `Q8_1` cache (`q8-1-epilogue.cuh`), `convstore`, `mixprep`, `relbias`, `f32` `Gated-DeltaNet` nearly stock (`+2/-2`) | `f3` GDN family focuses on BF16/gfx11 WMMA chunked prefill + small-kernel fusions in a large out-of-tree `ggml-cuda-try-fuse.cu` | Upstream-friendly `fusion.cu` patterns (`fused_gdn_gate_beta_f32`, chronological `ssm_conv_silu_qkl2_f32`, inline DPP `Q8_1` epilogues in `norm.cu`/`unary.cu`), `float4` `80`-CU `Gated-DeltaNet`, native `v_permlanex16_b32` + `v_pk_max_f16`, and `80`-CU `J = 32` MMQ guard |
| **Upper-Layer Speculative Tooling** | Extensive `common/speculative.cpp` additions (`+499/-10`: cost-aware adaptive draft length, `d2t` reduced draft vocab, per-request RNG) | Integrated 4-axis adaptive MTP framework + server prompt admission | Intentionally omitted to stay a clean drop-in `ggml-cuda` backend patch set |

**Compatibility note:** Because `llama-cpp-navi21-optimizations` modifies zero files outside `ggml/src/ggml-cuda/`, its 8 patches apply cleanly with `git am -3` onto upstream `llama.cpp` `b13665` (`868803eb5`). If you run `llama-navi21-furnace` or `rdna-boosts` and want their upper-layer server features (such as adaptive draft length or `d2t` draft vocab), keep the kernel-level `ggml-cuda` implementations cleanly separated — do not double-stack conflicting `fattn-*.cuh`, `mmvq.cu`, or `fusion.cu` patches on top of each other without re-running `scripts/audit_hip_resources.py`, `test-backend-ops`, and Gate B KLD checks.

---

## Field Notes

https://nocthoughts.com/2026/12/04/navi21-gfx1030-rocm-hip-optimizations-for-llama-cpp.html

## Support Efforts

https://ko-fi.com/nocthoughts

## Credits & Acknowledgments

- **Kenneth Perry** — Author, hardware methodology, `rocprofv3` validation, and Gate A–D benchmarking
- **Gemini 4 Carbon** — Lead architectural planning, Navi 21 VGPR/LDS/MALL analysis, negative-ablation diagnosis, and qualification review
- **Gemini 4 Hydrogen** — Execution subagents for HIP kernel authoring, `audit_hip_resources.py` / `llvm-objdump` ISA checks, `rocprofv3` tracing, and A/B benchmarking across Phases 0–5
- **Upstream `llama.cpp` / `The ggml authors`** — Base `ggml-cuda` framework and MIT-licensed foundation

## License

Released under the **MIT License** ([`LICENSE`](./LICENSE)) for frictionless compatibility with upstream `llama.cpp`.
