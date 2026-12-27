# AMD RDNA 2 (`gfx1030` / Navi 21 / RX 6900 XT) `llama.cpp` Optimization Technical Dossier

- **Hardware Target:** AMD Radeon RX 6900 XT (`Navi 21 XTX`, RDNA 2 `gfx1030`, `16,368 MiB` GDDR6 @ `512 GB/s`, `80` Compute Units / `40` WGPs, Wave32 native SIMD32, `128 MB` Infinity Cache / `MALL`, `64 KiB` LDS per CU, `1,024` 32-bit VGPRs per SIMD32 in `8`-VGPR allocation granules, native `v_dot4_i32_i8`, `v_dot8_u32_u4`, `v_dot2_f32_f16`, `v_pk_fma_f16`, Wave32 DPP + `v_permlanex16_b32`, `s_bcnt1_i32_b32`; no WMMA / Matrix Cores)
- **Toolchain & Evidence Basis:** Linux ROCm `7.2` HIP (`hipcc` / `clang++`), `llvm-objcopy`, `llvm-readobj --notes`, `llvm-objdump`, `rocprofv3` (`--kernel-trace --hip-runtime-trace --memory-copy-trace --scratch-memory-trace`), `test-backend-ops`, `llama-perplexity`, `llama-bench`, and `llama-server`
- **Current Codebase Base & Stack (`b13665`):** Upstream `llama.cpp` commit `868803eb5` (`b13665`) -> `8e0a273e3` (`8` atomic patches `0001..0008`, `18` files strictly inside `ggml/src/ggml-cuda/`, `+2,143 / -324` lines; `10,304` kernels audited across `163` HSACOs, `0` non-Wave32, `0` spills/scratch across all target families)
- **Current Evaluation Suite (`b13665`):** `Qwen3-8B-Q8_0`, `Gemma-4-12B-Q6_K_XL`, `Mellum2.1-12B-A2.5B-Q6_K`, `LFM2.5-24B-A2B-Q4_K_M`, `MiniCPM5-15B-A2.5B-Q4_K_M`, `gpt-oss-20b-MXFP4`, plus `GATED_DELTA_NET` `perf` — full dataset in [`../benchmarks/b13665_rebase_868803eb.md`](../benchmarks/b13665_rebase_868803eb.md)
- **Historical Archive (`ee46715` / `b12927`):** Sections 1–4 below document the superseded 14-patch `ee46715` (`29a7f76..4e7c7f2`) Phases 0–5 campaign preserved for architectural rationale and negative-ablation provenance.

---

## 0. Current Canonical `b13665` Stack (`868803eb5..8e0a273e3`, 8 Patches)

| Patch | Area | Summary (Upstream `b13665` Forward-Port) |
|---|---|---|
| `0001` | `MMVQ_PARAMETERS_RDNA2` | `B=1` simple/non-K types (`Q4_0..Q5_1`, `Q8_0`, `MXFP4`, `NVFP4`) `nwarps=2/4, rpb=2` + `halve_iters` factor `6`; preserves `#34732` `nwarps=1, rpb=1` (`B=1` K-quants) and `nwarps=1, rpb=2` (`B=2..8`) |
| `0002` | Wave32 DPP | Native `v_permlanex16_b32`, `update_dpp`, `v_pk_max_f16` preserving `#32867` `row_mask`/`mask_fallback_is_x` |
| `0003` | `flash_attn_ext_rdna2` | `fattn-rdna2.cuh` (`D in {64,128,256}`, `Q8_0`/`Q4_0`/`Q4_1`/`F16` KV, `v_dot8_u32_u4`, `DECL_FATTN_MASK(3)`), gated to `K->ne[1] >= 512 && Q->ne[1] <= 2` |
| `0004` | IQ / LDS LUTs | Bit-parallel `ggml_cuda_iq_negate4` (`v_xad_u32`+`v_perm_b32`) & `s_bcnt1_i32_b32` (`IQ2_XXS`/`IQ3_XXS`/`IQ3_S`), `B>=2` LDS LUTs, `B=1` `IQ3_XXS` hoist; keeps upstream `#35243`/`#35307` `IQ2_XS`/`IQ2_S` and `#34122` `[TAG_CONVERT_SCRATCH]` |
| `0005` | Zero-Spill FA | Eliminates `385` `flash_attn_tile`/`flash_attn_ext_vec` spill/scratch kernels (incl. `#31234` `Q4_0`/`Q8_0`); quantized `D=128` -> `cols=32`, `D=256` -> `cols=16`, `fattn-vec` `nthreads_KQ_q` |
| `0006` | Zero-Spill MMQ | `J=8,16 -> (128,2,32)`; keeps `#35431` `Q4_K`/`Q5_K`/`Q6_K` `J=32..48 I=128` (`Q6_K J=24` at `I=64`); drops `J=64->32` override; traps dead HIP `NO_DEVICE_CODE` stubs via `__builtin_trap()` |
| `0007` | Thin `mmvf` | Z-tiled `col_blocks_in_z` routing thin RDNA2 `F32`/`F16`/`BF16` matmuls (`B<=64`, `nrows<=128`) to `mmvf` |
| `0008` | `Gated-DeltaNet` | Coalesced `float4` `S_v=128` Wave32 layout + `2 * nsm` (`80`-CU) launch, gated to `n_tokens <= 4 \|\| H * n_seqs * (S_v / 16) < 2 * nsm` |

- **Superseded & dropped from `ee46715` (`0010..0012`):** `Qwen3.5` `ssm_conv_state` & GDN prologue fusion (`#33868`/`#34076`/`#34386`/`#34787`), `RMS_NORM -> MUL` `Q8_1` scratch (`#34122`), and `Q2_K`/`Q4_0`/`Q4_1`/`IQ2_XS`/`IQ2_S` MMQ layouts (`#35431`/`#35103`/`#35243`) are upstream in `b13665`.
- **Use `-DGGML_HIP_NO_VMM=ON`** (not legacy `GGML_ROCM_NO_VMM`). See [`../benchmarks/b13665_rebase_868803eb.md`](../benchmarks/b13665_rebase_868803eb.md) for Gate A–D results (`25,551/25,551` `test-backend-ops`, `Mean KLD = 0.000000` on `f16` KV).

---

## Historical Archive: Phases 0–5 (`ee46715` / `b12927`, Superseded by `b13665` Above)

- **Archived Codebase Base & Stack:** Upstream `llama.cpp` commit `ee46715` (`b12927`) -> commits `29a7f76..4e7c7f2` (`14` atomic patches, `28` files strictly inside `ggml/src/ggml-cuda/`, `+4,264 / -485` lines)
- **Archived Evaluation Models (`Qwen3.5` hybrid Gated-DeltaNet + gated-attention MTP models, `D = 256`, `gqa_ratio = 6` on 27B and `4` on 9B):**
  - `Qwen3.5-9B-MTP-UD-Q4_K_XL.gguf` (`5.8 GiB`, `Q4_K`/`Q6_K`)
  - `Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf` (`4.1 GiB`, `3.0625 bpw`)
  - `Qwen3.5-27B-MTP-UD-IQ3_XXS.gguf` (`11.36 GiB`, `block_count=65`, `24Q/4KV`, `48` GDN + `16` Attention + `1` MTP)

---

## 1. Navi 21 (`gfx1030`) Architectural Mechanics Governing This Campaign

1. **Wave32 Register-File Allocation & `nsm = 40` WGP Semantics:**
   On RDNA 2 (`gfx1030`), each dual-CU Workgroup Processor (WGP) runs Wave32 on `2` SIMD32 units per CU (`1,024` VGPRs per SIMD32 allocated in `8`-VGPR granules, up to `16` waves/SIMD32 = `32` waves/CU; `64 KiB` LDS/CU):
   - `<= 64` VGPRs (`<= 8` granules): `16 waves/SIMD32` (`32 waves/CU`, 100%)
   - `<= 128` VGPRs: `8 waves/SIMD32` (`16 waves/CU`, 50%)
   - `> 256` VGPRs or hostcall `abort()` paths: register spilling into private scratch (`Scratch > 0`), collapsing occupancy and saturating memory latency.
   Separately, HIP `info.devices[id].nsm` reports **40** (WGPs) rather than **80** (physical CUs) on `gfx1030`. Upstream heuristics keyed to `nsm` under-fill half the chip whenever grid counts sit between `40` and `80` blocks.
2. **Stock `libggml-hip.so` Baseline Bloat (`3,470` Spilling Kernels):**
   Static `.hip_fatbin` inspection of upstream `ee46715` built for `gfx1030` revealed `3,470 / 7,632` (`45.5%`) unique kernels carrying private scratch or VGPR spills (`mul_mat_q<(ggml_type)10, 64>`: `256` VGPRs, `2,372 B` scratch, `788` VGPR spills). Notably, disabled `NO_DEVICE_CODE;` stubs pulled `abort()` hostcall scratch into kernel families across FlashAttention (`273` kernels) and MMQ (`1,299` kernels).
3. **`MMVQ_PARAMETERS_RDNA2` Fallback (`0/18` Decode Wins vs. Mesa RADV):**
   Upstream mapped `MMVQ_PARAMETERS_RDNA2` onto single-warp `nwarps = 1, rpb = 1` fallbacks, capping Wave32 occupancy at `50%` (`16/32` waves/CU) and conceding `-6%` to `-14%` on every single-token decode (`tg128`) case to Mesa RADV Vulkan (`0/18` HIP wins in Phase 0).
4. **FlashAttention `FP16` KV Staging & Missing F16 Draft Vector Kernel:**
   Because RDNA 2 lacks WMMA Matrix Cores, upstream routed small-batch quantized-KV (`Q8_0`/`Q4_0`/`Q4_1`) FlashAttention (`B = 1..8`) through standalone `dequantize_block_*_f16` staging buffers plus `flash_attn_tile` (`pp >= 3`), inflating global memory writes, polluting the `128 MB` Infinity Cache (`MALL`), and leaving `F16` KV draft-head attention (`Qwen3.5` MTP) on `flash_attn_tile`.
5. **Hybrid `Qwen3.5` AQL Launch & `quantize_q8_1` Overhead:**
   Each token step on `Qwen3.5` hybrid models dispatches dozens of small `Gated-DeltaNet`, `SSM_CONV -> SiLU -> Q/K L2 Norm`, `RMSNorm`, and `quantize_q8_1` kernels. On `9b_mtp2_server req2`, inter-kernel AQL dispatch gaps consumed `215.84 ms` (`31.0%` of GPU wall time) even with `hipGraphLaunch` active.

---

## 2. Five-Phase Commit Stack (`ee46715..4e7c7f2`, `14` Patches)

All changes reside strictly under `ggml/src/ggml-cuda/` across `28` files (`+4,264 / -485` lines), leaving non-RDNA2 HIP, CUDA, Vulkan, and CPU codepaths unchanged.

### Phase 1 (`29a7f76`, `5a19b24`): Wave32 `MMVQ_PARAMETERS_RDNA2` & Native RDNA DPP
- **Patch `0001` (`29a7f76`, `mmvq.cu`):** Decoupled `MMVQ_PARAMETERS_RDNA2` from `MMVQ_PARAMETERS_RDNA3_5` and enabled `should_halve_iters` (`B = 1`: `2` warps by default, promoted to `4` warps / `32` waves per CU on low-VGPR no-LUT K-quants when K-tail idle ratio is low; `B = 2..4`: `nwarps = 4, rpb = 2` on simple/K types and `2, 2` on LUT IQ types; `B = 5..8`: `2, 2`).
- **Patch `0002` (`5a19b24`, `vendors/hip.h`, `common.cuh`, `fattn-vec.cuh`, `fattn-tile.cuh`):** Implemented `__builtin_amdgcn_permlanex16` (`v_permlanex16_b32`), explicit `bound_ctrl` `update_dpp`, native Wave32 `warp_reduce_sum`/`warp_reduce_max`, and single-instruction `v_pk_max_f16` (`ggml_cuda_hmax2`), opting out three `flash_attn_tile` reductions (`allow_permlane=false`) to prevent new spills.

### Phase 2 (`96a3a6b`, `d60bd26`): Zero-Scratch FlashAttention & Wave32 `flash_attn_ext_rdna2`
- **Patch `0003` (`96a3a6b`, `fattn-common.cuh`, `fattn-tile.cuh`, `fattn-vec.cuh`):** Eliminated all `273/273` FlashAttention scratch/spill kernels via `#if defined(GGML_USE_HIP) __builtin_trap()` stub cleanup, RDNA2-sized `ggml_cuda_fattn_tile_get_config_amd_rdna2`, branchless `addrspace(1)` zero-page selection, and compile-time `sinks` `VKQ[j]` indexing.
- **Patch `0004` (`d60bd26`, `fattn-rdna2.cuh`, `fattn-vec.cuh`, `fattn.cu`):** Added `flash_attn_ext_rdna2` (`D in {64, 128, 256}`, `B = 1..8`, `Q8_0`/`Q4_0`/`Q4_1` KV) using bijective block-owner `Q8_1` register caching (`8` `v_dot4_i32_i8` per block), conflict-free padded `KV_smem` staging, packed `v_pk_fma_f16` `VKQ` accumulators, and exact `ncols1 in {1,2,3,4}` GQA tiling (`0` dummy columns on `mtp2`/`mtp3`). Cut `rocprofv3` active GPU time by `-15.9%` (`9b_pp4_d16k`) to `-16.4%` (`27b_pp4_d16k`) and dropped `KV Dequant Stage` on `9b_mtp2_server` by `-92%` (`400 -> 32`).

### Phase 3 (`e686085`, `5604bd7`): Bit-Parallel IQ, Context `Q8_1` Cache & Zero-Spill MMQ
- **Patch `0005` (`e686085`, `common.cuh`, `ggml-cuda.cu`, `fusion.{cuh,cu}`, `mmq-load-tiles.cuh`, `mmvq.cu`, `vecdotq.cuh`):** Verified `[1, 62]` IQ grid bounds for carry-free two's-complement `v_xad_u32` + `v_perm_b32` bit-parallel sign negation, gated cooperative LDS IQ LUT staging to `B >= 2` (`GGML_RDNA2_IQ_LDS_MIN_NCOLS=2`), added `q8_1_cache_*` context caching (`-40` `quantize_q8_1` dispatches/tok on 9B, `-80/tok` on 27B) with overlap invalidation and graph-capture safety, enabled `B = 1` `Gate+Up` IQ activation hoisting (`mmvq_dot_iq3xxs_with_y`), and restricted `RPB=2` at `B = 1` to `mmvq_rdna2_simple_or_k`.
- **Patch `0006` (`5604bd7`, `mmq-config-rdna2.cuh`, `mmq-few.cu`, `mmq-vec-dot.cuh`, `mmq.cuh`):** Eliminated all `1,299` MMQ/MMQ-few spills via `#if defined(GGML_USE_HIP) __builtin_trap()` stub cleanup and a per-family `(256/128, 2, 32/64/128, J)` hybrid tile schedule in `mmq-config-rdna2.cuh` (`Q2_K` down to `512` threads `1` warp/row at `J=64`), lifting `pp16` on `9b_q4kxl` `+11.0%` with `0` spills (`1,760` MMQ + `45..53` MMQ-few kernels at `bad=0`).

### Phase 4 (`5c7deff`, `ba316c5`): Lossless `v_dot8_u32_u4` FA & 80-CU `J=32` Saturation
- **Patch `0007` (`5c7deff`, `common.cuh`, `fattn-rdna2.cuh`):** Added `GGML_HIP_DOT8_AVAILABLE` intrinsics (`__builtin_amdgcn_udot8` / `sdot8` plus exact nibble-plane packer `ggml_hip_pack_u8_pair_to_u4`) and deployed lossless `v_dot8_u32_u4` in `flash_attn_ext_rdna2` for `Q4_0`/`Q4_1` KV (`sw`, `uhi`, `ulo` reconstructed via `((uhi << 4) + ulo) - (sw << 7)`), amortizing `Q` nibble packing once in the `O(1)` prologue across up to `16k` KV tokens (`0` `v_dot4`, `0` spills, `-32.2%` FA kernel active time vs `q8_0` at `d=16k`).
- **Patch `0008` (`ba316c5`, `mmq.cu`):** Preserved `J_best = 32` (`I = 64`) in `ggml_cuda_mul_mat_q` on RDNA2 when `ntiles64 < 2 * nsm` (`80` physical CUs) and `cfg32.I < cfg64.I` fits in LDS, eliminating `40%..80%` CU under-fill at `pp64` and flipping `9b_q4kxl pp64@d0` past Mesa RADV (`1.005x..1.011x`).

### Phase 5 (`e1be8d5..4e7c7f2`): `Qwen3.5` GDN/SSM Fusion, `Q8_1` Epilogues & `F16` KV FA
- **Patch `0009` (`e1be8d5`, `mmvf.cu`, `gated-delta-net-mma.cu`):** Guarded `gated-delta-net-mma.cu` (`!defined(RDNA2)`), added `col_blocks_in_z` `gridDim.z` batch tiling in `mmvf.cu`, and routed thin RDNA2 F32/F16/BF16 matmuls (`ne11 <= 64`, `src0_ne[1] <= 128`, etc.) to `mmvf` instead of `rocBLAS`, boosting `pp16..64` by `+10.1%..+34.7%` across `9B` and `27B`.
- **Patch `0010` (`9bd566d`, `gated_delta_net.{cuh,cu}`, `fusion.cu`):** Fused `mm_alpha -> add(dt_bias) -> softplus * ssm_a -> mm_beta -> sigmoid` into `fused_gdn_gate_beta_f32` (`ggml_nrows <= 64`, batch-independent `graph_optimize` deps).
- **Patch `0011` (`0469123`, `ssm-conv.{cuh,cu}`, `fusion.cu`):** Fused `SSM_CONV` + state scatter + `SiLU` + split-head `Q`/`K` RMS/L2 norm into `ssm_conv_silu_qkl2_f32` and `ssm_conv_long_token_silu_qkl2_f32` with a `std::rotate` graph pre-pass and chronological causal accumulation ordering (`Mean KLD = -0.000000`).
- **Patch `0012` (`4088ac5`, `common.cuh`, `ggml-cuda.cu`, `norm.{cuh,cu}`, `unary.{cuh,cu}`, `fusion.cu`):** Promoted inline `Q8_1` MMVQ cache epilogues into `rms_norm_f32` (`8`-lane sub-warp DPP) and `unary_gated_op_kernel` (Wave32) via 16-node ahead lookup, cutting `Quantize Q8_1` dispatches `-75.2%` on decode (`129 -> 32`) and `-73.7%` on `9b_mtp2_server` (`3,688 -> 970`).
- **Patch `0013` (`2b0d574`, `gated_delta_net.cu`):** Switched non-KDA Wave32 `S_v == 128` Gated-DeltaNet to `cols_per_warp = 1, vec4_col = true` (`float4` coalesced state loads/stores when 16-byte aligned) and `2 * nsm = 80`-CU launch geometry.
- **Patch `0014` (`4e7c7f2`, `fattn-rdna2.cuh`, `fattn-vec.cuh`, `fattn.cu`):** Added native `GGML_TYPE_F16` K and V paths to `flash_attn_ext_rdna2` (streaming 8-byte `uint2` LDS loads + `v_dot2_f32_f16` against prescaled `half2` queries), moving all `68/68` draft-head `F16` FlashAttention dispatches in `9b_mtp2_server` off `flash_attn_tile` and boosting direct `-ctk f16 -ctv f16` (`d=8192`) by `+6.34%..+22.21%`.

---

## 3. Critical Negative Experiments & Reverted Ablations

Every regression caught during the 5 phases was diagnosed via disassembly / `rocprofv3` / KLD and reverted before committing:

1. **Non-Temporal (`__builtin_nontemporal_load` / `slc`) Loads for `MALL` Bypass (`Phase 3 p3c_mall_slc`, rejected):** Bypassing `L2`/`MALL` on weight reads crushed multi-warp/small-context cache reuse: `9b_q4kxl tg128` fell `-22%` (`68.88 -> 53.21 tok/s`), `9b_iq3xxs` fell `-13%` (`88.92 -> 77.38 tok/s`), and `27b_iq3xxs` fell `-10%` (`31.98 -> 28.75 tok/s`).
2. **Unconstrained `MMVQ` Activation Fusion Above `B = 1` (`Phase 3 p3b_fuse_q8cache`, rejected):** Setting `FUSE_MAX_NCOLS = 8` bloated multi-column `MMVQ` VGPRs (`101 -> 175`), collapsing `p8` from `480.61 -> 334.09 tok/s` (`9b_iq3xxs`) and `164.55 -> 103.03 tok/s` (`27b_iq3xxs`); capped cleanly at `GGML_RDNA2_MMVQ_FUSE_MAX_NCOLS = 1`.
3. **Host-Pass `v_dot8_i32_i4` (`sdot8`) Quantization in FlashAttention (`Phase 4 p4a_fa_sdot8`, rejected):** Clamping `Q` to `[-119, +119]` so signed `sdot8` ran in one pass slightly trimmed FA VGPRs (`119 -> 111`), **but** exceeded the Gate B quality ceiling on `9b_q4kxl q4_0` (`Mean KLD = 0.001653 > 0.001`, `99.0% KLD = 0.011082 > 0.01`, `Same top p = 98.301%`) and slowed `9b_iq3xxs pp3..8@d8k` by `-2.4%..-4.2%`.
4. **Per-Iteration `v_dot8_u32_u4` (`udot8`) in `MMVQ` & `MMQ` (`Phase 4 p4b/p4c`, rejected):** Unlike FlashAttention (`O(1)` prologue packing amortized across thousands of KV tokens), `v_dot8` has the same `1 op/cycle` SIMD32 throughput as `v_dot4` on RDNA2. Inside short `K`-loops (`MMVQ`/`MMQ`), extra nibble packing + weight-sum compensation (`sw`) bloated `MMVQ Q4_K B=8` VGPRs (`104 -> 114`, `56.2% -> 50.0%` occ, `pp8` `-4.82%`), spilled `MMQ J=64` (`220..340 B` scratch), and raised `MMQ J=16..32` `s_waitcnt` counts from `37..38` to `84..85` (`pp16..32` `-13.3%..-17.5%`).
5. **Non-Chronological Causal Summation in `SSM_CONV` (`Phase 5 P5-C`, fixed before keep):** Initial `ssm_conv_silu_qkl2_f32` accumulated `x_new * w[k1]` into `sumf` before `hist[0..k1-1]`, causing `q4_0 ub=4` `Mean KLD = 0.001784` on `9b_q4kxl`. Restoring strict chronological `sumf = 0; hist[0..k1-1]*w[0..k1-1]; sumf += x_new*w[k1]` dropped `Mean KLD` to `-0.000000` (`Same top p = 100.000%`).
6. **`GGML_CUDA_GRAPH_CHUNK_SIZE` `1024` / `0` (`Phase 5 P5-E3`, rejected):** Both values trailed default `512` on `9b_mtp2` server runs (`99.67` and `98.45 tok/s` vs `100.20 tok/s`); kept default `512`.

---

## 4. Final Qualification Summary (`4e7c7f2` vs. `ee46715`)

- **Gate A (`scripts/audit_hip_resources.py`):** `8,098` unique kernels across `143` HSACOs, `non_wave32_count = 0`, `1,896` unrelated legacy scratch/spill kernels remaining (down from `3,470` in Phase 0), and **`0` spills / `0` scratch** across all `11` active inference kernel families (`323` `mul_mat_vec_q`, `1,760` `mul_mat_q`, `45` `mul_mat_q_few`, `436` `flash_attn_tile`, `95` `flash_attn_ext_vec`, `312` `flash_attn_ext_rdna2`, `33` `gated_delta_net`/`fused_gdn`, `56` `ssm_conv`, `672` `mul_mat_vec_f`, `76` `rms_norm_f32`, `28` `unary_gated_op_kernel`).
- **Gate B (`test-backend-ops` & WikiText-2 6-Chunk PPL/KLD):** `7/7` op suites `100%` pass (`FLASH_ATTN_EXT` `4466/4466`, `MUL_MAT` `2845/2845`, `MUL_MAT_ID` `1099/1099`, `RMS_NORM` `121/121`, `SOFT_MAX` `241/241`, `GATED_DELTA_NET` `94/94`, `SSM_CONV` `75/75`). WikiText-2 `9b_q4kxl ub=512` (`Mean KLD = 0.000000`, `Same top p = 100.000%`), `q4_0 ub=4` (`Mean KLD = -0.000000`, `Same top p = 100.000%`), `9b_iq3xxs` (`PPL = 8.0638`), and `27b_iq3xxs` (`PPL = 6.7556`) match baseline.
- **`rocprofv3` Hardware Traces (`13` Workloads):** `Scratch_Size == 0` on every dispatch; decode kernels/pass dropped `-37.1%..-37.3%`, `pp16` active GPU time fell `-22.4%..-26.2%` (`wall -43.3%..-43.8%`), `9b_mtp2_server req2` dispatches fell `-24.7%` (`29,717 -> 22,366`), and inter-kernel AQL dispatch gaps fell `-34.6%` (`215.840 -> 141.248 ms`).
- **Complete Benchmarks:** See [`../benchmarks/phase5_comparison.md`](../benchmarks/phase5_comparison.md) and [`../benchmarks/RESULTS_LEDGER.md`](../benchmarks/RESULTS_LEDGER.md).

---

## 5. Credits & Acknowledgments

- **Author & Validation Lead:** Kenneth Perry
- **Lead Architectural & Planning Agent:** Gemini 4 Carbon (RDNA 2 ISA/VGPR occupancy modeling, ablation design, negative-result diagnosis, and gate review)
- **Execution Subagents:** Gemini 4 Hydrogen (HIP kernel implementation, `audit_hip_resources.py` / `llvm-objdump` ISA checks, `rocprofv3` tracing, Gate B/C/D validation across Phases 0–5)
- **Upstream Base:** `llama.cpp` / `The ggml authors` (`ggml-cuda` under the MIT License)
