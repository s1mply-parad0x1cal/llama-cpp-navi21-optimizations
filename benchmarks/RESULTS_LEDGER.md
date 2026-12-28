# Optimization Results Ledger — AMD Navi 21 (`gfx1030`, RX 6900 XT 16 GB)

> [!NOTE]
> **Historical `ee46715` (`b12927`) archive only.** For the current `b13665` (`868803eb5..8e0a273e3`, 8-patch) dataset, read [`b13665_rebase_868803eb.md`](./b13665_rebase_868803eb.md) instead.
> Use line-range reads below to avoid pulling this 118 KB legacy ledger into context.

## Quick Table of Contents (Historical `ee46715`)
- [Phase 0 — Stock Upstream Baseline (`ee46715` vs. RADV)](#phase-0--stock-upstream-baseline-ee46715-hip-baseline-vs-vulkan-baseline-radv) (lines 24–148)
- [Phase 1 — `MMVQ_PARAMETERS_RDNA2` & Wave32 DPP](#phase-1--wave32-audit-mmvq_parameters_rdna2-tuning--native-dpp-reductions-m7_1ab) (lines 154–338)
- [Phase 2 — FlashAttention Scratch Elimination & Wave32 Tile/Vec](#phase-2--flashattention-gfx1030-scratch-elimination--wave32-tilevec-tuning-96a3a6b-d60bd26) (lines 339–525)
- [Phase 3 — MMQ / Quantized Matmul & Dequantization](#phase-3--mmq--quantized-matmul--dequantization-gfx1030-tuning) (lines 526–722)
- [Phase 4 — `v_dot8` INT4 Dot Product & `pp64` Grid Saturation](#phase-4--native-v_dot8_i32_i4--v_dot8_u32_u4-8-way-int4-dot-product--pp64-grid-saturation) (lines 723–933)
- [Phase 5 — `Qwen3.5` GDN/SSM Fusion, `Q8_1` Epilogues & F16 KV FA](#phase-5--qwen35-hybrid-gated-deltanet--ssm_conv-fusion-q8_1-epilogue-cache--f16-kv-flashattention) (lines 934–end)

---

- **Hardware Target:** RX 6900 XT (`gfx1030`, `80` CUs, Wave32, `128 MiB` MALL/L3, `512 GB/s` GDDR6, `255 W` socket PPT / `-50 mV` UV)
- **Upstream Pin:** `ee46715` (`b12927`)
- **Models:** `Qwen3.5-9B-MTP-UD-Q4_K_XL` (`5.8 GiB`), `Qwen3.5-9B-MTP-UD-IQ3_XXS` (`4.1 GiB`), `Qwen3.5-27B-MTP-UD-IQ3_XXS` (`11.36 GiB`)
- **Mandatory Gates:** Gate A (`SCRATCH: 0`, `non_wave32: 0`, VGPR/LDS/occ tracking) | Gate B (`test-backend-ops` 100% + WikiText-2 PPL integrity) | Gate C (`llama-bench -r 3`) | Gate D (`llama-server draft-mtp` wall-clock + VRAM/GTT residency)

---

## Phase 0 — Stock Upstream Baseline (`ee46715`, `hip-baseline` vs. `vulkan-baseline` RADV)

### Gate A & Gate B Summary (`ROCm0` `hip-baseline`)
- **Gate A (`libggml-hip.so.1.1.1`):** `7,632` kernels across `143` HSACOs | `non_wave32 = 0` | `spills_or_scratch = 3,470` (stock baseline; `flash_attn_tile<256, 256, 4, 2>` triggers `12 B/thread` / `2,621,440 B` runtime scratch allocation at `27b_pp3/4_d16k`).
- **Gate B `test-backend-ops`:** `FLASH_ATTN_EXT` `4466/4466` | `MUL_MAT` `2845/2845` | `GATED_DELTA_NET` `94/94` | `SSM_CONV` `75/75` (all `2/2 backends passed`).
- **Gate B WikiText-2 PPL (`6 chunks, -c 512 -fa on -ctk q8_0 -ctv q8_0`):** `9b_q4kxl = 7.7948 +/- 0.51295` | `9b_iq3xxs = 8.0638 +/- 0.52629` | `27b_iq3xxs = 6.7556 +/- 0.43297`.

### Gate C Baseline (`llama-bench`, `-fa 1 -t 8 -r 3`)

#### `9b_q4kxl` (`Qwen3.5-9B-MTP-UD-Q4_K_XL.gguf`)
| KV | `p` | `n` | `d` | HIP (`tok/s`) | RADV (`tok/s`) | `HIP / RADV` |
|---|---:|---:|---:|---:|---:|---:|
| `q8_0/q8_0` | 512 | 0 | 0 | 1634.35 +/- 14.84 | 1607.73 +/- 0.11 | 1.017x |
| `q8_0/q8_0` | 0 | 128 | 0 | 65.92 +/- 0.40 | 73.05 +/- 0.12 | 0.902x |
| `q8_0/q8_0` | 2 | 0 | 8192 | 99.71 +/- 18.25 | 72.17 +/- 8.80 | 1.382x |
| `q8_0/q8_0` | 3 | 0 | 8192 | 154.53 +/- 8.71 | 109.37 +/- 18.09 | 1.413x |
| `q8_0/q8_0` | 4 | 0 | 8192 | 192.10 +/- 10.08 | 136.02 +/- 19.29 | 1.412x |
| `q8_0/q8_0` | 8 | 0 | 8192 | 283.26 +/- 9.91 | 190.47 +/- 100.93 | 1.487x |
| `q8_0/q8_0` | 0 | 128 | 8192 | 64.25 +/- 0.16 | 69.99 +/- 0.18 | 0.918x |
| `q8_0/q8_0` | 2 | 0 | 16384 | 109.97 +/- 6.22 | 66.90 +/- 5.40 | 1.644x |
| `q8_0/q8_0` | 3 | 0 | 16384 | 145.08 +/- 6.67 | 95.49 +/- 9.37 | 1.519x |
| `q8_0/q8_0` | 4 | 0 | 16384 | 181.88 +/- 7.62 | 117.54 +/- 11.10 | 1.547x |
| `q8_0/q8_0` | 8 | 0 | 16384 | 270.78 +/- 8.54 | 210.13 +/- 19.78 | 1.289x |
| `q8_0/q8_0` | 0 | 128 | 16384 | 62.37 +/- 0.28 | 67.87 +/- 0.15 | 0.919x |
| `q4_0/q4_0` | 512 | 0 | 0 | 1628.09 +/- 16.34 | 1591.43 +/- 16.37 | 1.023x |
| `q4_0/q4_0` | 0 | 128 | 0 | 65.87 +/- 0.38 | 71.14 +/- 0.42 | 0.926x |
| `q4_0/q4_0` | 2 | 0 | 8192 | 98.61 +/- 15.85 | 79.07 +/- 17.01 | 1.247x |
| `q4_0/q4_0` | 3 | 0 | 8192 | 157.43 +/- 7.81 | 128.07 +/- 33.00 | 1.229x |
| `q4_0/q4_0` | 4 | 0 | 8192 | 192.71 +/- 9.97 | 161.56 +/- 38.70 | 1.193x |
| `q4_0/q4_0` | 8 | 0 | 8192 | 284.10 +/- 12.11 | 232.15 +/- 142.75 | 1.224x |
| `q4_0/q4_0` | 0 | 128 | 8192 | 64.18 +/- 0.05 | 69.52 +/- 0.04 | 0.923x |
| `q4_0/q4_0` | 2 | 0 | 16384 | 104.21 +/- 5.63 | 68.18 +/- 7.49 | 1.528x |
| `q4_0/q4_0` | 3 | 0 | 16384 | 146.14 +/- 6.79 | 101.57 +/- 13.63 | 1.439x |
| `q4_0/q4_0` | 4 | 0 | 16384 | 182.08 +/- 8.63 | 126.97 +/- 15.27 | 1.434x |
| `q4_0/q4_0` | 8 | 0 | 16384 | 270.75 +/- 9.69 | 225.53 +/- 28.76 | 1.201x |
| `q4_0/q4_0` | 0 | 128 | 16384 | 62.99 +/- 0.18 | 67.66 +/- 0.25 | 0.931x |

#### `9b_iq3xxs` (`Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf`)
| KV | `p` | `n` | `d` | HIP (`tok/s`) | RADV (`tok/s`) | `HIP / RADV` |
|---|---:|---:|---:|---:|---:|---:|
| `q8_0/q8_0` | 512 | 0 | 0 | 1951.65 +/- 23.47 | 1431.18 +/- 10.07 | 1.364x |
| `q8_0/q8_0` | 0 | 128 | 0 | 83.91 +/- 0.66 | 95.87 +/- 0.04 | 0.875x |
| `q8_0/q8_0` | 2 | 0 | 8192 | 113.15 +/- 22.90 | 69.37 +/- 10.15 | 1.631x |
| `q8_0/q8_0` | 3 | 0 | 8192 | 180.03 +/- 13.90 | 107.27 +/- 16.40 | 1.678x |
| `q8_0/q8_0` | 4 | 0 | 8192 | 220.06 +/- 16.11 | 131.22 +/- 18.77 | 1.677x |
| `q8_0/q8_0` | 8 | 0 | 8192 | 310.91 +/- 13.31 | 206.48 +/- 25.68 | 1.506x |
| `q8_0/q8_0` | 0 | 128 | 8192 | 79.54 +/- 0.58 | 90.39 +/- 0.29 | 0.880x |
| `q8_0/q8_0` | 2 | 0 | 16384 | 132.29 +/- 8.99 | 68.11 +/- 5.86 | 1.942x |
| `q8_0/q8_0` | 3 | 0 | 16384 | 173.00 +/- 9.22 | 99.98 +/- 9.58 | 1.730x |
| `q8_0/q8_0` | 4 | 0 | 16384 | 210.14 +/- 10.68 | 118.73 +/- 10.86 | 1.770x |
| `q8_0/q8_0` | 8 | 0 | 16384 | 304.34 +/- 10.55 | 198.21 +/- 20.08 | 1.535x |
| `q8_0/q8_0` | 0 | 128 | 16384 | 79.11 +/- 0.08 | 86.67 +/- 0.23 | 0.913x |
| `q4_0/q4_0` | 512 | 0 | 0 | 1928.34 +/- 23.55 | 1443.85 +/- 1.65 | 1.336x |
| `q4_0/q4_0` | 0 | 128 | 0 | 84.15 +/- 0.27 | 95.45 +/- 0.32 | 0.882x |
| `q4_0/q4_0` | 2 | 0 | 8192 | 117.05 +/- 22.82 | 77.04 +/- 19.65 | 1.519x |
| `q4_0/q4_0` | 3 | 0 | 8192 | 189.42 +/- 10.94 | 120.36 +/- 25.57 | 1.574x |
| `q4_0/q4_0` | 4 | 0 | 8192 | 228.64 +/- 13.52 | 161.48 +/- 38.93 | 1.416x |
| `q4_0/q4_0` | 8 | 0 | 8192 | 319.67 +/- 11.28 | 249.80 +/- 53.80 | 1.280x |
| `q4_0/q4_0` | 0 | 128 | 8192 | 82.29 +/- 0.37 | 90.71 +/- 0.43 | 0.907x |
| `q4_0/q4_0` | 2 | 0 | 16384 | 125.36 +/- 8.36 | 68.87 +/- 8.34 | 1.820x |
| `q4_0/q4_0` | 3 | 0 | 16384 | 176.05 +/- 10.85 | 102.47 +/- 13.96 | 1.718x |
| `q4_0/q4_0` | 4 | 0 | 16384 | 214.79 +/- 11.81 | 121.79 +/- 17.52 | 1.764x |
| `q4_0/q4_0` | 8 | 0 | 16384 | 305.74 +/- 12.46 | 203.27 +/- 24.89 | 1.504x |
| `q4_0/q4_0` | 0 | 128 | 16384 | 80.51 +/- 0.32 | 87.14 +/- 0.31 | 0.924x |

#### `27b_iq3xxs` (`Qwen3.5-27B-MTP-UD-IQ3_XXS.gguf`)
| KV | `p` | `n` | `d` | HIP (`tok/s`) | RADV (`tok/s`) | `HIP / RADV` |
|---|---:|---:|---:|---:|---:|---:|
| `q8_0/q8_0` | 512 | 0 | 0 | 585.44 +/- 2.56 | 423.42 +/- 0.92 | 1.383x |
| `q8_0/q8_0` | 0 | 128 | 0 | 30.69 +/- 0.08 | 33.40 +/- 0.01 | 0.919x |
| `q8_0/q8_0` | 2 | 0 | 8192 | 46.87 +/- 5.17 | 39.31 +/- 2.63 | 1.192x |
| `q8_0/q8_0` | 3 | 0 | 8192 | 70.89 +/- 2.62 | 56.50 +/- 4.04 | 1.255x |
| `q8_0/q8_0` | 4 | 0 | 8192 | 78.75 +/- 2.63 | 65.75 +/- 4.96 | 1.198x |
| `q8_0/q8_0` | 8 | 0 | 8192 | 105.65 +/- 2.26 | 89.75 +/- 4.84 | 1.177x |
| `q8_0/q8_0` | 0 | 128 | 8192 | 29.53 +/- 0.03 | 32.60 +/- 0.03 | 0.906x |
| `q8_0/q8_0` | 2 | 0 | 16384 | 49.00 +/- 1.88 | 37.73 +/- 2.17 | 1.299x |
| `q8_0/q8_0` | 3 | 0 | 16384 | 66.16 +/- 2.53 | 51.95 +/- 3.55 | 1.274x |
| `q8_0/q8_0` | 4 | 0 | 16384 | 74.61 +/- 2.39 | 60.93 +/- 2.95 | 1.225x |
| `q8_0/q8_0` | 8 | 0 | 16384 | 101.49 +/- 2.08 | 83.09 +/- 3.49 | 1.221x |
| `q8_0/q8_0` | 0 | 128 | 16384 | 28.59 +/- 0.18 | 30.94 +/- 0.03 | 0.924x |
| `q4_0/q4_0` | 512 | 0 | 0 | 584.11 +/- 2.51 | 414.02 +/- 0.76 | 1.411x |
| `q4_0/q4_0` | 0 | 128 | 0 | 30.68 +/- 0.06 | 32.65 +/- 0.01 | 0.940x |
| `q4_0/q4_0` | 2 | 0 | 8192 | 46.71 +/- 3.70 | 39.30 +/- 3.31 | 1.189x |
| `q4_0/q4_0` | 3 | 0 | 8192 | 71.33 +/- 3.09 | 56.45 +/- 4.68 | 1.264x |
| `q4_0/q4_0` | 4 | 0 | 8192 | 79.21 +/- 2.99 | 65.52 +/- 5.38 | 1.209x |
| `q4_0/q4_0` | 8 | 0 | 8192 | 105.37 +/- 2.53 | 76.80 +/- 26.15 | 1.372x |
| `q4_0/q4_0` | 0 | 128 | 8192 | 29.77 +/- 0.06 | 31.63 +/- 0.02 | 0.941x |
| `q4_0/q4_0` | 2 | 0 | 16384 | 45.77 +/- 1.91 | 37.42 +/- 2.56 | 1.223x |
| `q4_0/q4_0` | 3 | 0 | 16384 | 67.05 +/- 2.77 | 53.18 +/- 3.65 | 1.261x |
| `q4_0/q4_0` | 4 | 0 | 16384 | 75.63 +/- 2.26 | 63.12 +/- 3.99 | 1.198x |
| `q4_0/q4_0` | 8 | 0 | 16384 | 101.62 +/- 2.07 | 85.23 +/- 3.53 | 1.192x |
| `q4_0/q4_0` | 0 | 128 | 16384 | 29.16 +/- 0.03 | 31.04 +/- 0.06 | 0.939x |

### Gate D Baseline (`llama-server draft-mtp`, `q8_0/q8_0`)

| Run | Prompt | HIP `pp` | RADV `pp` | HIP `tg` | RADV `tg` | HIP Acc% | RADV Acc% | HIP Wall (s) | RADV Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `27b_iq3xxs_mtp2` | `short_greedy` | 366.6 | 200.8 | 50.54 | 48.32 | 64.9% | 57.0% | 5.24 | 5.63 |
| `27b_iq3xxs_mtp2` | `short_temp07` | 359.5 | 208.7 | 50.09 | 49.37 | 64.4% | 59.2% | 5.29 | 5.50 |
| `27b_iq3xxs_mtp2` | `ctx4k_greedy` | 534.1 | 373.7 | 48.15 | 50.90 | 67.7% | 70.3% | 16.66 | 21.89 |
| `27b_iq3xxs_mtp3` | `short_greedy` | 362.3 | 203.1 | 44.54 | 47.13 | 52.7% | 50.5% | 5.92 | 5.76 |
| `27b_iq3xxs_mtp3` | `short_temp07` | 359.5 | 212.3 | 43.71 | 44.61 | 52.4% | 46.4% | 6.03 | 6.05 |
| `27b_iq3xxs_mtp3` | `ctx4k_greedy` | 537.7 | 378.9 | 44.25 | 51.89 | 56.7% | 64.4% | 16.92 | 21.57 |
| `9b_iq3xxs_mtp2` | `short_greedy` | 1038.0 | 542.1 | 114.36 | 115.08 | 60.4% | 55.4% | 2.30 | 2.35 |
| `9b_iq3xxs_mtp2` | `short_temp07` | 1035.8 | 655.9 | 110.25 | 112.86 | 57.4% | 52.4% | 2.38 | 2.37 |
| `9b_iq3xxs_mtp2` | `ctx4k_greedy` | 1705.4 | 1221.7 | 105.70 | 117.79 | 60.5% | 72.9% | 5.79 | 7.17 |
| `9b_q4kxl_mtp2` | `short_greedy` | 893.8 | 632.9 | 90.65 | 99.33 | 56.7% | 55.8% | 2.89 | 2.68 |
| `9b_q4kxl_mtp2` | `short_temp07` | 896.4 | 729.5 | 89.62 | 105.99 | 56.1% | 62.4% | 2.92 | 2.50 |
| `9b_q4kxl_mtp2` | `ctx4k_greedy` | 1484.6 | 1362.9 | 94.76 | 99.06 | 69.4% | 60.5% | 6.58 | 6.90 |
| `9b_q4kxl_mtp3` | `short_greedy` | 916.3 | 652.6 | 88.49 | 101.87 | 49.5% | 48.1% | 2.96 | 2.61 |
| `9b_q4kxl_mtp3` | `short_temp07` | 921.8 | 717.7 | 82.18 | 102.64 | 43.2% | 49.0% | 3.18 | 2.58 |
| `9b_q4kxl_mtp3` | `ctx4k_greedy` | 1494.8 | 1367.7 | 95.18 | 99.58 | 60.9% | 51.6% | 6.54 | 6.88 |

### VRAM & GTT Residency (Baseline)
| Run | HIP VRAM (`MiB`) | HIP `dGTT` (`MiB`) | RADV VRAM (`MiB`) | RADV `dGTT` (`MiB`) |
|---|---:|---:|---:|---:|
| `27b_iq3xxs bench d8k/16k` | 13336.7 -> 14979.1 | +30.1 | 2308.2 -> 15240.9 | +1275.9 |
| `27b_iq3xxs mtp2` | 2309.8 -> 15277.0 | +36.1 | 2556.3 -> 15170.7 | +651.8 |
| `27b_iq3xxs mtp3` | 2311.7 -> 15482.9 | +54.1 | 2617.0 -> 15014.8 | +620.7 |
| `9b_iq3xxs mtp2` | 2376.4 -> 7438.9 | +22.1 | 2269.8 -> 6867.0 | +549.6 |
| `9b_q4kxl mtp2` | 2503.0 -> 8922.0 | +22.1 | 2360.0 -> 8540.3 | +668.4 |
| `9b_q4kxl mtp3` | 2697.5 -> 9057.8 | +18.1 | 2449.8 -> 8547.2 | +645.3 |

---

## Phase 1–5 Campaign Log
*(No kernel changes attempted during Phase 0; entries will record every winning commit and rejected ablation at Phases 1–5.)*

---

## Phase 1 — Wave32 Audit, `MMVQ_PARAMETERS_RDNA2` Tuning & Native DPP Reductions (`m7_1ab`)

### Phase 1 Code Changes (`gfx1030-optimizations`, pinned on `ee46715`)
- **Commit 1 (`ggml/src/ggml-cuda/mmvq.cu`)**: Decoupled `MMVQ_PARAMETERS_RDNA2` from `MMVQ_PARAMETERS_RDNA3_5` (device & host `get_device_table_id`) and enabled `should_halve_iters` (`case 1` + `MMVQ_PARAMETERS_RDNA2`):
  - `ncols_dst == 1`: `rpb = small_k ? nwarps : 1` for all types; default `nwarps = 2`, promoted to `nwarps = 4` by `should_halve_iters` for low-VGPR/no-LUT types (`mmvq_rdna2_simple_or_k`: `Q4_0..Q8_0`, `MXFP4`, `NVFP4`, `Q4_K..Q6_K`, `IQ4_NL`, `IQ4_XS`) only when K-loop tail idleness is low (`idle * 8 <= iters_wide * 2`). This promotes `K=4096/12288` (9B) to `4` warps (`32/32` waves/CU) while keeping `K=5120` (27B `Q5_K` `output.weight` and `48x Q4_K` `attn_qkv`) and LUT-heavy IQ/low-bit types (`IQ3_XXS`, `IQ2_*`, `IQ3_S`, `Q2_K`, `Q3_K`) at `2` warps (`32/32` waves/CU without 2.5-trip warp idleness).
  - `ncols_dst == 2..4`: `nwarps = 4, rpb = 2` for `mmvq_rdna2_simple_or_k`, and `nwarps = 2, rpb = 2` for IQ/low-bit types (`Q3_K`, `IQ3_XXS`, `IQ2_*`).
  - `ncols_dst == 5..8`: `nwarps = 2, rpb = 2` for all quant types.
- **Commit 2 (`ggml/src/ggml-cuda/{vendors/hip.h,common.cuh,fattn-vec.cuh,fattn-tile.cuh}`)**: Native Wave32 DPP, `v_permlanex16_b32`, and `v_pk_max_f16`:
  - Added `ggml_hip_permlanex16<only_lane0_is_used, bound_ctrl>` (`__builtin_amdgcn_permlanex16`), explicit `bound_ctrl` on `ggml_hip_dpp_update`, and `__builtin_memcpy` 32-bit casts in `vendors/hip.h`.
  - Switched RDNA Wave32 `warp_reduce_sum` (`float` & `half2`) and `warp_reduce_max` (`float` & `half2`, `bound_ctrl=false` for `fmaxf`) to `update_dpp` + `v_permlanex16_b32`, and lowered `ggml_cuda_hmax2` on RDNA/CDNA/GCN5 to single-instruction `v_pk_max_f16`.
  - Opted out 3 call sites in `fattn-tile.cuh` (`allow_permlane=false`) so `flash_attn_tile` incurs zero new VGPR/scratch spills.
- **Profiling & Environment Note**: Desktop `gfx` clients (`antigravity`, `steamwebhelper`, `chrome`) drew `4–7%` `engine_busy` during Phase 1 (vs `2%` in Phase 0), so candidate selection used interleaved `-r 5` paired runs against `builds/hip-baseline` (`m7_final_selection`). Following an earlier `rocprofv3 -i pmc` SIGABRT (`error code 38`), `gfx1030` sysfs `gpu_busy_percent` remains latched at `99%` (`DEEP_SLEEP: DISABLED`) while idle DRM compute usage is `0.0%`; all Phase 1 traces used `--kernel-trace --hip-runtime-trace` only (no `-i pmc`).

### Sub-Experiment Ablation Log (`results/phase1/ablation/`)

#### Single-Change & MMVQ Screening Sweeps (`ablate_phase1.sh -r 3`, `q8_0/q8_0`)
| Candidate | Gate A Spills (New) | 9B-Q4K `tg@d0` | 9B-Q4K `pp4@16k` | 9B-Q4K `pp8@16k` | 9B-Q4K `tg@16k` | 9B-IQ3 `tg@d0` | 9B-IQ3 `pp8@16k` | 27B-IQ3 `tg@d0` | 27B-IQ3 `pp4@16k` | 27B-IQ3 `pp8@16k` | 27B-IQ3 `tg@16k` | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `m1_generic4` | 3470 (0) | 67.87 | 195.64 | 313.36 | 64.29 | 84.88 | 376.56 | 29.23 | 78.41 | 129.66 | 27.35 | 4w LUT contention & VGPR drop on 27B IQ3 (`-4.74%`) |
| `m2_rdna4mix` | 3470 (0) | 66.95 | 192.58 | 311.21 | 63.32 | 83.91 | 372.44 | 30.51 | 77.57 | 128.41 | 28.37 | 8w half-idle on `K=4096` (`Q4_K` slower) |
| `m3_2row2warp` | 3470 (0) | 66.35 | 192.74 | 313.80 | 62.95 | 85.43 | 377.49 | 30.53 | 78.41 | 129.48 | 28.55 | Won 9B IQ3 (`+1.81%`), trailed M1 on `Q4_K` |
| `m4a_hybrid` | 3470 (0) | 66.62 | 192.47 | 315.45 | 64.42 | 83.46 | 373.74 | 29.42 | 77.20 | 128.13 | 27.48 | Rejected (`IQ3 rpb=4` 120 VGPRs, `small_k` bloated Q4_K) |
| `m4b_hybrid_2warp_batch` | 3470 (0) | 67.37 | 188.98 | 311.39 | 63.77 | 85.45 | 374.51 | 30.55 | 85.15 | 129.82 | 28.77 | 27B `pp4/8` surged, `Q4_K pp3/4` slowed vs M1 |
| `m4_final1a` | 3470 (0) | 67.99 | 196.23 | 315.82 | 64.11 | 86.39 | 377.01 | 30.70 | 85.25 | 130.15 | 28.70 | Strong `9B`+`pp8`, `-1.5%` on 27B `tg@d0` paired |
| `m5_1warp2row` | 3469 (0) | 63.62 | 190.58 | 312.63 | 60.69 | 83.88 | 364.66 | 30.42 | 83.60 | 129.15 | 28.50 | Rejected (`nwarps=1` capped at `16/32` waves/CU) |
| `1b_dpp` | 3469 (5) | 68.86 | 199.28 | 318.69 | 65.23 | 87.47 | 381.70 | 31.13 | 84.54 | 129.30 | 28.58 | Rejected (`+5` increased spills in `flash_attn_tile`) |
| `1b_dpp_lane0` | 3470 (0) | 68.76 | 188.79 | 303.48 | 62.24 | 82.73 | 367.82 | 30.30 | 83.71 | 127.49 | 28.13 | Rejected (`update_dpp`+`shfl_xor(16)` slower) |
| `1b_dpp_clean` | 3469 (0) | 66.75 | 187.83 | 307.97 | 63.07 | 84.51 | 365.72 | 30.11 | 83.40 | 128.82 | 28.16 | Clean Gate A (`3469`, 0 new spills); paired with `m7` |

#### Paired Iso-Load `-r 5` Final Selection (`m7_final_selection`, `q8_0/q8_0`, `engine_busy=5%`)
| Model | Metric | `hip-baseline` | `m7_1a` (`mmvq.cu` only) | `m7_1ab` (`mmvq.cu` + `1b_dpp_clean`) | `m7_1ab` vs `hip-baseline` |
|---|---|---:|---:|---:|---:|
| `9b_q4kxl` | `tg@d0` | 65.64 | 66.54 | 66.69 | +1.60% |
| `9b_q4kxl` | `tg@d16k` | 62.33 | 63.08 | 63.33 | +1.60% |
| `9b_q4kxl` | `pp4@d0` | 198.71 | 217.95 | 217.57 | +9.49% |
| `9b_q4kxl` | `pp4@d16k` | 181.48 | 193.18 | 194.48 | +7.16% |
| `9b_iq3xxs` | `tg@d0` | 84.78 | 85.01 | 85.41 | +0.75% |
| `9b_iq3xxs` | `tg@d16k` | 79.29 | 79.11 | 79.66 | +0.47% |
| `9b_iq3xxs` | `pp4@d0` | 239.28 | 257.30 | 255.79 | +6.90% |
| `9b_iq3xxs` | `pp4@d16k` | 212.88 | 225.40 | 227.50 | +6.87% |
| `27b_iq3xxs` | `tg@d0` | 30.81 | 30.61 | 30.37 | -1.42% |
| `27b_iq3xxs` | `tg@d16k` | 28.71 | 28.09 | 28.55 | -0.54% |
| `27b_iq3xxs` | `pp4@d0` | 82.76 | 94.26 | 88.09 | +6.44% |
| `27b_iq3xxs` | `pp4@d16k` | 74.91 | 77.20 | 85.16 | +13.68% |

### Gate A — Wave32, Scratch, VGPR & Occupancy Audit (`results/phase1/gate_ab/hip_phase1_kernels.json`)
- Audited **7638** kernels across 143 HSACOs: `non_wave32_count = 0`, total spill/scratch kernels = **3469** (Phase 0 baseline: **3470**), new/increased spill kernels vs baseline = **0**.

| Kernel Family | Count (P1 / P0) | Max VGPR | Max LDS (B) | Min CU Occ | Scratch / VGPR Spills |
|---|---:|---:|---:|---:|---:|
| `mul_mat_vec_q` | 323 / 317 | 175 | 3072 | 10/32 | 0 |
| `quantize_q8_1` | 2 / 2 | 10 | 0 | 32/32 | 0 |
| `rms_norm` | 86 / 86 | 44 | 256 | 32/32 | 0 |
| `soft_max` | 30 / 30 | 170 | 256 | 8/32 | 0 |
| `flash_attn_ext_vec` | 95 / 95 | 256 | 8704 | 8/32 | 19 |

### Gate B — Correctness, Perplexity & KL Divergence (`results/phase1/gate_ab/`)
| Check | Phase 1 Result | Phase 0 Baseline | Delta / Status |
|---|---|---|---|
| `test-backend-ops -o FLASH_ATTN_EXT` | 4466/4466 tests passed (`ROCm0`) | 4466/4466 tests passed | PASS |
| `test-backend-ops -o MUL_MAT` | 2845/2845 tests passed (`ROCm0`) | 2845/2845 tests passed | PASS |
| `test-backend-ops -o MUL_MAT_ID` | 1099/1099 tests passed (`ROCm0`) | 1099/1099 tests passed | PASS |
| `test-backend-ops -o RMS_NORM` | 121/121 tests passed (`ROCm0`) | 121/121 tests passed | PASS |
| `test-backend-ops -o SOFT_MAX` | 241/241 tests passed (`ROCm0`) | 241/241 tests passed | PASS |
| `test-backend-ops -o GATED_DELTA_NET` | 94/94 tests passed (`ROCm0`) | 94/94 tests passed | PASS |
| `test-backend-ops -o SSM_CONV` | 75/75 tests passed (`ROCm0`) | 75/75 tests passed | PASS |
| WikiText-2 6-chunk `9b_q4kxl` | PPL `7.794800 ±   0.512946` | PPL `7.794805 ±   0.512947` | `Mean KLD = 0.000000 ±   0.000000`, `RMS dP = 0.001 ± 0.000 %`, `Same top p = 100.000 ± 0.000 %` |
| WikiText-2 6-chunk `9b_iq3xxs` | PPL `8.0638 +/- 0.52629` | PPL `8.0638 +/- 0.52629` | Exact match (`0.0000`) |
| WikiText-2 6-chunk `27b_iq3xxs` | PPL `6.7556 +/- 0.43297` | PPL `6.7556 +/- 0.43297` | Exact match (`0.0000`) |

### `rocprofv3 --kernel-trace` Verification (Steady-State Pass Breakdown vs Phase 0, No `-i pmc`)
| Workload | Phase 0 Active (ms) | Phase 1 Active (ms) | Delta | P0 MMVQ (ms) | P1 MMVQ (ms) | MMVQ Delta | P0 FA Vec (ms) | P1 FA Vec (ms) | P0 Wall (ms) | P1 Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_tg16_d0` | 13.405 | 13.224 | -1.35% | 11.790 | 11.676 | -0.97% | 0.157 | 0.155 | 16.807 | 16.620 |
| `9b_tg16_d16k` | 14.236 | 14.040 | -1.38% | 11.813 | 11.683 | -1.10% | 0.904 | 0.878 | 17.886 | 17.539 |
| `27b_tg16_d0` | 28.930 | 29.564 | +2.19% | 25.368 | 25.869 | +1.97% | 0.323 | 0.331 | 35.510 | 36.165 |
| `27b_pp4_d16k` | 49.352 | 43.832 | -11.18% | 38.566 | 33.016 | -14.39% | 0.000 | 0.000 | 125.873 | 127.573 |

### Gate C — Full `llama-bench` 72-Row Matrix (`results/phase1/hip/*_bench.jsonl`, `r=3`, `-fa 1`)
| Model | KV | Test | Phase 1 HIP (tok/s) | Phase 0 HIP (tok/s) | vs P0 HIP | Phase 0 RADV (tok/s) | vs P0 RADV |
|---|---|---|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `q8_0` | `pp512@d0` | 1677.17 | 1634.35 | +2.62% | 1607.73 | 1.043x |
| `9b_q4kxl` | `q8_0` | `tg128@d0` | 67.19 | 65.92 | +1.92% | 73.05 | 0.920x |
| `9b_q4kxl` | `q8_0` | `pp2@d8k` | 103.25 | 99.71 | +3.55% | 72.17 | 1.431x |
| `9b_q4kxl` | `q8_0` | `pp3@d8k` | 158.72 | 154.53 | +2.71% | 109.37 | 1.451x |
| `9b_q4kxl` | `q8_0` | `pp4@d8k` | 204.31 | 192.10 | +6.35% | 136.02 | 1.502x |
| `9b_q4kxl` | `q8_0` | `pp8@d8k` | 326.89 | 283.26 | +15.40% | 190.47 | 1.716x |
| `9b_q4kxl` | `q8_0` | `tg128@d8k` | 65.02 | 64.25 | +1.21% | 69.99 | 0.929x |
| `9b_q4kxl` | `q8_0` | `pp2@d16k` | 110.17 | 109.97 | +0.18% | 66.90 | 1.647x |
| `9b_q4kxl` | `q8_0` | `pp3@d16k` | 146.11 | 145.08 | +0.71% | 95.49 | 1.530x |
| `9b_q4kxl` | `q8_0` | `pp4@d16k` | 191.56 | 181.88 | +5.32% | 117.54 | 1.630x |
| `9b_q4kxl` | `q8_0` | `pp8@d16k` | 309.60 | 270.78 | +14.34% | 210.13 | 1.473x |
| `9b_q4kxl` | `q8_0` | `tg128@d16k` | 63.37 | 62.37 | +1.59% | 67.87 | 0.934x |
| `9b_q4kxl` | `q4_0` | `pp512@d0` | 1669.56 | 1628.09 | +2.55% | 1591.43 | 1.049x |
| `9b_q4kxl` | `q4_0` | `tg128@d0` | 66.84 | 65.87 | +1.48% | 71.14 | 0.940x |
| `9b_q4kxl` | `q4_0` | `pp2@d8k` | 101.47 | 98.61 | +2.91% | 79.07 | 1.283x |
| `9b_q4kxl` | `q4_0` | `pp3@d8k` | 158.94 | 157.43 | +0.96% | 128.07 | 1.241x |
| `9b_q4kxl` | `q4_0` | `pp4@d8k` | 207.59 | 192.71 | +7.72% | 161.56 | 1.285x |
| `9b_q4kxl` | `q4_0` | `pp8@d8k` | 329.57 | 284.10 | +16.00% | 232.15 | 1.420x |
| `9b_q4kxl` | `q4_0` | `tg128@d8k` | 65.34 | 64.18 | +1.81% | 69.52 | 0.940x |
| `9b_q4kxl` | `q4_0` | `pp2@d16k` | 109.43 | 104.21 | +5.01% | 68.18 | 1.605x |
| `9b_q4kxl` | `q4_0` | `pp3@d16k` | 148.16 | 146.14 | +1.38% | 101.57 | 1.459x |
| `9b_q4kxl` | `q4_0` | `pp4@d16k` | 194.06 | 182.08 | +6.58% | 126.97 | 1.528x |
| `9b_q4kxl` | `q4_0` | `pp8@d16k` | 313.59 | 270.75 | +15.82% | 225.53 | 1.390x |
| `9b_q4kxl` | `q4_0` | `tg128@d16k` | 63.87 | 62.99 | +1.39% | 67.66 | 0.944x |
| `9b_iq3xxs` | `q8_0` | `pp512@d0` | 1989.18 | 1951.65 | +1.92% | 1431.18 | 1.390x |
| `9b_iq3xxs` | `q8_0` | `tg128@d0` | 84.86 | 83.91 | +1.14% | 95.87 | 0.885x |
| `9b_iq3xxs` | `q8_0` | `pp2@d8k` | 120.60 | 113.15 | +6.58% | 69.37 | 1.738x |
| `9b_iq3xxs` | `q8_0` | `pp3@d8k` | 185.24 | 180.03 | +2.89% | 107.27 | 1.727x |
| `9b_iq3xxs` | `q8_0` | `pp4@d8k` | 241.45 | 220.06 | +9.72% | 131.22 | 1.840x |
| `9b_iq3xxs` | `q8_0` | `pp8@d8k` | 389.46 | 310.91 | +25.27% | 206.48 | 1.886x |
| `9b_iq3xxs` | `q8_0` | `tg128@d8k` | 82.02 | 79.54 | +3.12% | 90.39 | 0.907x |
| `9b_iq3xxs` | `q8_0` | `pp2@d16k` | 133.28 | 132.29 | +0.75% | 68.11 | 1.957x |
| `9b_iq3xxs` | `q8_0` | `pp3@d16k` | 170.70 | 173.00 | -1.33% | 99.98 | 1.707x |
| `9b_iq3xxs` | `q8_0` | `pp4@d16k` | 224.27 | 210.14 | +6.73% | 118.73 | 1.889x |
| `9b_iq3xxs` | `q8_0` | `pp8@d16k` | 372.70 | 304.34 | +22.46% | 198.21 | 1.880x |
| `9b_iq3xxs` | `q8_0` | `tg128@d16k` | 79.39 | 79.11 | +0.35% | 86.67 | 0.916x |
| `9b_iq3xxs` | `q4_0` | `pp512@d0` | 1986.11 | 1928.34 | +3.00% | 1443.85 | 1.376x |
| `9b_iq3xxs` | `q4_0` | `tg128@d0` | 84.67 | 84.15 | +0.62% | 95.45 | 0.887x |
| `9b_iq3xxs` | `q4_0` | `pp2@d8k` | 120.56 | 117.05 | +3.01% | 77.04 | 1.565x |
| `9b_iq3xxs` | `q4_0` | `pp3@d8k` | 187.59 | 189.42 | -0.97% | 120.36 | 1.559x |
| `9b_iq3xxs` | `q4_0` | `pp4@d8k` | 241.96 | 228.64 | +5.83% | 161.48 | 1.498x |
| `9b_iq3xxs` | `q4_0` | `pp8@d8k` | 390.25 | 319.67 | +22.08% | 249.80 | 1.562x |
| `9b_iq3xxs` | `q4_0` | `tg128@d8k` | 82.20 | 82.29 | -0.11% | 90.71 | 0.906x |
| `9b_iq3xxs` | `q4_0` | `pp2@d16k` | 132.59 | 125.36 | +5.77% | 68.87 | 1.925x |
| `9b_iq3xxs` | `q4_0` | `pp3@d16k` | 172.03 | 176.05 | -2.28% | 102.47 | 1.679x |
| `9b_iq3xxs` | `q4_0` | `pp4@d16k` | 228.84 | 214.79 | +6.54% | 121.79 | 1.879x |
| `9b_iq3xxs` | `q4_0` | `pp8@d16k` | 373.57 | 305.74 | +22.19% | 203.27 | 1.838x |
| `9b_iq3xxs` | `q4_0` | `tg128@d16k` | 80.85 | 80.51 | +0.42% | 87.14 | 0.928x |
| `27b_iq3xxs` | `q8_0` | `pp512@d0` | 600.36 | 585.44 | +2.55% | 423.42 | 1.418x |
| `27b_iq3xxs` | `q8_0` | `tg128@d0` | 30.69 | 30.69 | -0.01% | 33.40 | 0.919x |
| `27b_iq3xxs` | `q8_0` | `pp2@d8k` | 49.11 | 46.87 | +4.79% | 39.31 | 1.249x |
| `27b_iq3xxs` | `q8_0` | `pp3@d8k` | 70.09 | 70.89 | -1.13% | 56.50 | 1.241x |
| `27b_iq3xxs` | `q8_0` | `pp4@d8k` | 88.79 | 78.75 | +12.74% | 65.75 | 1.350x |
| `27b_iq3xxs` | `q8_0` | `pp8@d8k` | 130.24 | 105.65 | +23.28% | 89.75 | 1.451x |
| `27b_iq3xxs` | `q8_0` | `tg128@d8k` | 29.58 | 29.53 | +0.17% | 32.60 | 0.907x |
| `27b_iq3xxs` | `q8_0` | `pp2@d16k` | 49.90 | 49.00 | +1.84% | 37.73 | 1.322x |
| `27b_iq3xxs` | `q8_0` | `pp3@d16k` | 65.11 | 66.16 | -1.60% | 51.95 | 1.253x |
| `27b_iq3xxs` | `q8_0` | `pp4@d16k` | 83.29 | 74.61 | +11.64% | 60.93 | 1.367x |
| `27b_iq3xxs` | `q8_0` | `pp8@d16k` | 127.59 | 101.49 | +25.72% | 83.09 | 1.536x |
| `27b_iq3xxs` | `q8_0` | `tg128@d16k` | 28.59 | 28.59 | +0.01% | 30.94 | 0.924x |
| `27b_iq3xxs` | `q4_0` | `pp512@d0` | 597.16 | 584.11 | +2.23% | 414.02 | 1.442x |
| `27b_iq3xxs` | `q4_0` | `tg128@d0` | 30.71 | 30.68 | +0.08% | 32.65 | 0.941x |
| `27b_iq3xxs` | `q4_0` | `pp2@d8k` | 49.16 | 46.71 | +5.24% | 39.30 | 1.251x |
| `27b_iq3xxs` | `q4_0` | `pp3@d8k` | 71.67 | 71.33 | +0.48% | 56.45 | 1.270x |
| `27b_iq3xxs` | `q4_0` | `pp4@d8k` | 89.76 | 79.21 | +13.31% | 65.52 | 1.370x |
| `27b_iq3xxs` | `q4_0` | `pp8@d8k` | 135.90 | 105.37 | +28.98% | 76.80 | 1.770x |
| `27b_iq3xxs` | `q4_0` | `tg128@d8k` | 29.87 | 29.77 | +0.36% | 31.63 | 0.945x |
| `27b_iq3xxs` | `q4_0` | `pp2@d16k` | 49.54 | 45.77 | +8.25% | 37.42 | 1.324x |
| `27b_iq3xxs` | `q4_0` | `pp3@d16k` | 65.58 | 67.05 | -2.19% | 53.18 | 1.233x |
| `27b_iq3xxs` | `q4_0` | `pp4@d16k` | 81.84 | 75.63 | +8.20% | 63.12 | 1.297x |
| `27b_iq3xxs` | `q4_0` | `pp8@d16k` | 128.56 | 101.62 | +26.51% | 85.23 | 1.508x |
| `27b_iq3xxs` | `q4_0` | `tg128@d16k` | 29.19 | 29.16 | +0.10% | 31.04 | 0.940x |

### Gate D — Full `llama-server` MTP End-to-End Matrix (15 Prompts) & VRAM/GTT Telemetry
| Model / Draft | Case | P1 tg (tok/s) | P0 HIP tg | vs P0 tg | P0 RADV tg | vs RADV tg | P1 wall (s) | P0 wall (s) | vs P0 wall | Accept (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` mtp2 | `short_greedy` | 90.50 | 90.65 | -0.16% | 99.33 | 0.911x | 2.90 | 2.89 | -0.09% | 55.0% |
| `9b_q4kxl` mtp2 | `short_temp07` | 89.19 | 89.62 | -0.49% | 105.99 | 0.841x | 2.94 | 2.92 | -0.44% | 53.3% |
| `9b_q4kxl` mtp2 | `ctx4k_greedy` | 97.47 | 94.76 | +2.86% | 99.06 | 0.984x | 6.42 | 6.58 | +2.54% | 70.9% |
| `9b_q4kxl` mtp3 | `short_greedy` | 92.16 | 88.49 | +4.14% | 101.87 | 0.905x | 2.85 | 2.96 | +4.01% | 46.9% |
| `9b_q4kxl` mtp3 | `short_temp07` | 82.25 | 82.18 | +0.08% | 102.64 | 0.801x | 3.18 | 3.18 | +0.07% | 38.4% |
| `9b_q4kxl` mtp3 | `ctx4k_greedy` | 101.06 | 95.18 | +6.18% | 99.58 | 1.015x | 6.36 | 6.54 | +2.97% | 60.9% |
| `9b_iq3xxs` mtp2 | `short_greedy` | 118.60 | 114.36 | +3.70% | 115.08 | 1.031x | 2.22 | 2.30 | +3.57% | 65.9% |
| `9b_iq3xxs` mtp2 | `short_temp07` | 110.00 | 110.25 | -0.22% | 112.86 | 0.975x | 2.39 | 2.38 | -0.18% | 58.3% |
| `9b_iq3xxs` mtp2 | `ctx4k_greedy` | 113.34 | 105.70 | +7.23% | 117.79 | 0.962x | 5.58 | 5.78 | +3.76% | 69.8% |
| `27b_iq3xxs` mtp2 | `short_greedy` | 49.11 | 50.54 | -2.83% | 48.32 | 1.016x | 5.39 | 5.24 | -2.76% | 61.1% |
| `27b_iq3xxs` mtp2 | `short_temp07` | 53.31 | 50.09 | +6.44% | 49.37 | 1.080x | 4.98 | 5.29 | +6.23% | 70.6% |
| `27b_iq3xxs` mtp2 | `ctx4k_greedy` | 48.66 | 48.15 | +1.05% | 50.90 | 0.956x | 16.31 | 16.66 | +2.15% | 67.7% |
| `27b_iq3xxs` mtp3 | `short_greedy` | 49.55 | 44.54 | +11.24% | 47.13 | 1.051x | 5.34 | 5.92 | +10.88% | 50.3% |
| `27b_iq3xxs` mtp3 | `short_temp07` | 56.66 | 43.71 | +29.63% | 44.61 | 1.270x | 4.69 | 6.03 | +28.46% | 62.6% |
| `27b_iq3xxs` mtp3 | `ctx4k_greedy` | 49.83 | 44.25 | +12.60% | 51.89 | 0.960x | 16.21 | 16.92 | +4.38% | 56.7% |

#### Phase 1 VRAM & GTT Residency (`*_vram.json`)
| Run | P1 Base VRAM | P1 Peak VRAM | P1 dVRAM | P1 dGTT | P0 Peak VRAM | P0 dVRAM | P0 dGTT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl_mtp2` | 1934.7 | 8329.6 | 6394.9 | 48.1 | 8922.0 | 6419.0 | 22.1 |
| `9b_q4kxl_mtp3` | 1921.8 | 8226.8 | 6305.0 | 40.1 | 9057.8 | 6360.3 | 18.1 |
| `9b_iq3xxs_mtp2` | 1861.8 | 6834.9 | 4973.1 | 20.1 | 7438.9 | 5062.4 | 22.1 |
| `27b_iq3xxs_bench_d8k16k` | 12753.2 | 14407.3 | 1654.1 | 60.1 | 14979.1 | 1642.4 | 30.1 |
| `27b_iq3xxs_mtp2` | 1790.8 | 14670.5 | 12879.7 | 20.1 | 15277.0 | 12967.3 | 36.1 |
| `27b_iq3xxs_mtp3` | 1817.6 | 14673.2 | 12855.6 | 18.1 | 15482.9 | 13171.1 | 54.1 |

---

## Phase 2 — FlashAttention `gfx1030` Scratch Elimination & Wave32 Tile/Vec Tuning (`96a3a6b`, `d60bd26`)

### GPU1 (`RX 6900 XT`, `card2`) Utilization Review & Diagnostics (`results/phase2/gpu1_remediation_check.txt`)
- **Root cause confirmed**: `/dev/kfd` had `0` compute clients, DRM per-PID `compute=0.0%`, `gfx=1.7–3.8%` (KDE Plasma 6 Wayland desktop / GUI clients holding `1,744–1,965 MiB` VRAM), `UMC_ACTIVITY=2%`, junction `44 C`, and `PPT=62 W` (vs `281 W` limit). The `gpu_busy_percent: 99` / `DEEP_SLEEP: DISABLED` sysfs reading (`btop`) is a stale kernel `amdgpu` PM/perfmon refcount latched after an earlier Phase 0 `rocprofv3 -i pmc` SIGABRT (`error code 38`).
- **Safe user-space remediation tests**: Neither a clean single-op `rocprofv3 --pmc SQ_WAVES` teardown pass on `test-backend-ops -o SCALE` (`11/11` passed) nor `lact cli --gpu-id ... detach` + `reattach` cleared the kernel PM refcount; `amdgpu_gpu_recover` was intentionally skipped because `card2` drives the live Wayland desktop. A future normal system reboot will clear `gpu_busy_percent` back to idle; compute throughput and memory clocks are unaffected.

### Phase 2 Code Changes (`gfx1030-optimizations`, commits `96a3a6b` and `d60bd26`)
- **Commit 1 (`96a3a6b`, `ggml/src/ggml-cuda/{fattn-common.cuh,fattn-tile.cuh,fattn-vec.cuh}`)**: Eliminated all **273 / 273** FlashAttention scratch allocations and VGPR spills on `gfx1030`:
  - Replaced `NO_DEVICE_CODE;` stubs (`162` tile + `10` vec) with `#if defined(GGML_USE_HIP) __builtin_trap();` to avoid pulling `abort()` hostcall scratch into disabled stubs.
  - Added `ggml_cuda_fattn_tile_get_config_amd_rdna2` in `fattn-tile.cuh` sized for RDNA2's 1,024 VGPR/SIMD32 ceiling (including `(64, 64, 32, 128, 5, 64, 64)`), kept `allow_permlane=false` on 3 tile reductions, and restored branchless global `ggml_cuda_fattn_zero_u4` (`addrspace(1)`) pointer selection in `fattn-common.cuh` (`flash_attn_tile`: **0 / 436** bad kernels).
  - Tuned `fattn-vec.cuh` RDNA2 `nthreads_KQ_q` (`D >= 256 ? 8 : 4`), shrank dead `Q` arrays to `[1][1]`, removed runtime `break;` from unrolled loops, and rewrote `sinks` `VKQ[j]` indexing to compile-time constant `j` (`flash_attn_ext_vec`: **0 / 95** bad kernels).
- **Commit 2 (`d60bd26`, `ggml/src/ggml-cuda/{fattn-rdna2.cuh,fattn-vec.cuh,fattn.cu}`)**: Added Wave32-native `flash_attn_ext_rdna2` handling quantized-KV (`Q8_0`, `Q4_0`, `Q4_1`) attention for `B = 1..8`, `D in {64, 128, 256}`, eliminating `F16` KV staging buffers and `dequantize_block_*_f16` dispatches on decode and MTP verify batches:
  - **Bijective block-owner `Q * K^T` (`W = D/32` in `{2, 4, 8}`)**: Lane `sub_lane = threadIdx.x % W` holds one 32-element `Q8_1` block (`8` `int`s + `float2` = `10` VGPRs/col), chains `8` `ggml_cuda_dp4a` (`v_dot4_i32_i8`) ops per block before applying block scale/zero-point once, reduces via `warp_reduce_sum<W>`, and assigns row `r = W * sub_id + s` directly into lane `threadIdx.x == r`.
  - **Aligned coalesced LDS staging & bank-conflict-free stride**: Dynamically selects `16B`/`8B`/`4B`/`2B` coalesced global loads into conflict-free padded `KV_smem`, using `half2 VKQ` (`v_pk_fma_f16`) and hybrid `pre_deq_v_smem = (type_V != GGML_TYPE_Q8_0)` (raw `Q8_0` LDS + per-warp `dequantize_V`, vs cooperative `V -> half2` pre-dequantization on `Q4_0`/`Q4_1` to lift `dequantize_V_q4_0`'s `sched_group_barrier` out of the inner loop).
  - **Exact GQA + `mtp2` / `mtp3` tiling**: Dispatches `ncols2 = 6, nwarps = 6` (`27B`), `ncols2 = 4, nwarps = 4` (`9B`), `ncols2 = 2`, and `ncols1 in {1, 2, 3, 4}` (zero dummy columns on `B = 3` `mtp2` verify).

### Paired `-r 5` Ablation Log (`results/phase2/ablation/`, `-n 64`, `r=5`)
| Case | `p2_v1_single_h2` | `p2_v2_single_fp32` | `p2_v3_vdeq_h2` | `p2_v4_split_smem` | `p2_v5_27b_ncols2` | Winner |
|---|---:|---:|---:|---:|---:|---|
| 9B `q8_0` `tg64@d0` | 67.87 | 65.39 | 66.18 | 67.60 | - | `p2_v1_single_h2` |
| 9B `q8_0` `pp3@d8k` | 173.60 | 167.07 | 172.58 | 169.42 | - | `p2_v1_single_h2` |
| 9B `q8_0` `pp4@d8k` | 223.64 | 219.41 | 222.90 | 218.95 | - | `p2_v1_single_h2` |
| 9B `q8_0` `pp3@d16k` | 168.09 | 160.86 | 169.23 | 162.22 | - | `p2_v3_vdeq_h2` |
| 9B `q8_0` `pp4@d16k` | 215.49 | 205.20 | 209.80 | 209.69 | - | `p2_v1_single_h2` |
| 9B `q8_0` `pp8@d16k` | 326.67 | 315.54 | 325.88 | 324.26 | - | `p2_v1_single_h2` |
| 9B `q8_0` `tg64@d16k` | 64.32 | 63.15 | 63.98 | 63.24 | - | `p2_v1_single_h2` |
| 9B `q4_0` `pp3@d16k` | 156.90 | 154.96 | 164.76 | 155.33 | - | `p2_v3_vdeq_h2` |
| 9B `q4_0` `pp4@d16k` | 211.95 | 210.03 | 219.85 | 208.08 | - | `p2_v3_vdeq_h2` |
| 9B `q4_0` `tg64@d16k` | 61.93 | 61.61 | 65.71 | 61.41 | - | `p2_v3_vdeq_h2` |
| 27B `q8_0` `pp3@d0` | 78.25 | 78.14 | 78.29 | 78.60 | 77.27 | `p2_v4_split_smem` |
| 27B `q8_0` `tg64@d0` | 31.26 | 31.06 | 31.21 | 30.97 | 30.90 | `p2_v1_single_h2` |
| 27B `q8_0` `pp4@d8k` | 94.73 | 93.65 | 95.01 | 93.78 | 92.55 | `p2_v3_vdeq_h2` |
| 27B `q8_0` `pp3@d16k` | 72.41 | 70.39 | 70.71 | 70.67 | 64.64 | `p2_v1_single_h2` |
| 27B `q8_0` `pp4@d16k` | 90.52 | 87.37 | 89.60 | 89.57 | 87.80 | `p2_v1_single_h2` |
| 27B `q8_0` `tg64@d16k` | 28.62 | 28.53 | 28.39 | 28.43 | 28.47 | `p2_v1_single_h2` |
| 27B `q4_0` `pp3@d16k` | 64.10 | 67.40 | 71.36 | 67.73 | 54.73 | `p2_v3_vdeq_h2` |
| 27B `q4_0` `pp4@d16k` | 83.96 | 86.14 | 93.09 | 86.01 | 79.70 | `p2_v3_vdeq_h2` |
| 27B `q4_0` `tg64@d16k` | 25.90 | 26.72 | 29.64 | 26.73 | 26.77 | `p2_v3_vdeq_h2` |

- **Ablation KLD (`half2` vs `FP32` `VKQ` on `9b_q4kxl`, 6 chunks)**: Both `p2_v1_single_h2` and `p2_v2_single_fp32` measured `Mean PPL = 7.794800 ± 0.512946`, `Mean KLD = 0.000000 ± 0.000000`, `Max KLD = 0.000054`, `Same top p = 100.000 ± 0.000 %`. Final selection combines `use_half2_vkq = true`, `split_kv_smem = false`, `ncols2 = 6` at all depths for `gqa_ratio % 6 == 0`, and `pre_deq_v_smem = (type_V != GGML_TYPE_Q8_0)`.

### Gate A — Wave32, Scratch, VGPR & Occupancy Audit (`results/phase2/gate_ab/hip_phase2_kernels.json`)
- Audited **7909** unique kernels across **143** HSACOs: `non_wave32_count = 0`, total spill/scratch kernels = **3196** (Phase 1: **3469**, Phase 0: **3470**; **-273** spills/scratch eliminated).

| FlashAttention Family | Phase 2 Kernels | P2 Spills / Scratch | P1 Spills / Scratch | P0 Spills / Scratch | Max VGPR | Max LDS (B) |
|---|---:|---:|---:|---:|---:|---:|
| `flash_attn_tile` | 436 | 0 | 254 | 254 | 251 | 63488 |
| `flash_attn_ext_vec` | 95 | 0 | 19 | 20 | 253 | 8704 |
| `flash_attn_ext_rdna2` | 234 | 0 | - | - | 214 | 16640 |

### Gate B — Correctness, Perplexity & KL Divergence (`results/phase2/gate_ab/`)
| Check | Phase 2 Result | Reference Baseline | Delta / Status |
|---|---|---|---|
| `test-backend-ops -o FLASH_ATTN_EXT` | 4466/4466 tests passed (`ROCm0`) | 4466/4466 tests passed | PASS |
| `test-backend-ops -o MUL_MAT` | 2845/2845 tests passed (`ROCm0`) | 2845/2845 tests passed | PASS |
| `test-backend-ops -o MUL_MAT_ID` | 1099/1099 tests passed (`ROCm0`) | 1099/1099 tests passed | PASS |
| `test-backend-ops -o RMS_NORM` | 121/121 tests passed (`ROCm0`) | 121/121 tests passed | PASS |
| `test-backend-ops -o SOFT_MAX` | 241/241 tests passed (`ROCm0`) | 241/241 tests passed | PASS |
| `test-backend-ops -o GATED_DELTA_NET` | 94/94 tests passed (`ROCm0`) | 94/94 tests passed | PASS |
| `test-backend-ops -o SSM_CONV` | 75/75 tests passed (`ROCm0`) | 75/75 tests passed | PASS |
| WikiText-2 6-chunk `9b_q4kxl` (`-ub 512`) | PPL `7.794800 ± 0.512946` | Phase 0 `7.794805 ± 0.512947` | `Mean KLD = 0.000000 ± 0.000000`, `Same top p = 100.000 ± 0.000 %` |
| WikiText-2 6-chunk `9b_q4kxl` (`-ub 4`, `fattn-rdna2`) | PPL `7.783307 ± 0.512054` | `hip-baseline -ub 4` PPL `7.790380 ± 0.512687` (`Mean KLD = 0.000525`) | `Mean KLD = 0.000517 ± 0.000018`, `Same top p = 98.758 ± 0.283 %` |
| WikiText-2 6-chunk `9b_iq3xxs` (`-ub 512`) | PPL `8.0638 +/- 0.52629` | Phase 0 `8.0638 +/- 0.52629` | Exact match (`0.0000`) |
| WikiText-2 6-chunk `27b_iq3xxs` (`-ub 512`) | PPL `6.7556 +/- 0.43297` | Phase 0 `6.7556 +/- 0.43297` | Exact match (`0.0000`) |

### `rocprofv3 --kernel-trace` Verification (Steady-State Pass Breakdown vs Phase 1 & Phase 0, No `-i pmc`)
| Workload | P2 Active (ms) | P1 Active (ms) | P0 Active (ms) | vs P0 Active | P2 FA (ms) | P2 KV Deq (ms / cnt) | P0 FA + Deq (ms) | Scratch |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `9b_tg16_d0` | 13.240 | 13.224 | 13.405 | -1.23% | 0.193 | 0.000 / 0 | 0.157 | 0 |
| `9b_tg16_d16k` | 14.022 | 14.040 | 14.236 | -1.50% | 1.072 | 0.000 / 0 | 0.931 | 0 |
| `9b_pp3_d16k` | 16.194 | - | 18.271 | -11.37% | 1.388 | 0.000 / 0 | 1.791 | 0 |
| `9b_pp4_d16k` | 16.518 | - | 19.639 | -15.89% | 1.506 | 0.000 / 0 | 1.825 | 0 |
| `27b_tg16_d0` | 28.646 | 29.564 | 28.930 | -0.98% | 0.384 | 0.000 / 0 | 0.323 | 0 |
| `27b_tg16_d16k` | 32.170 | - | 32.128 | +0.13% | 3.432 | 0.000 / 0 | 2.574 | 0 |
| `27b_pp3_d16k` | 38.601 | - | 43.026 | -10.28% | 4.199 | 0.000 / 0 | 4.767 | 0 |
| `27b_pp4_d16k` | 41.262 | 43.832 | 49.352 | -16.39% | 4.467 | 0.000 / 0 | 4.720 | 0 |

- **`9b_mtp2_server` req2**: `KV Dequant Stage` dropped from **400** dispatches (**1.32 ms**) in Phase 0 down to **32** dispatches (**0.12 ms**, `-92%`, active on initial prompt/tail steps only), while verify batches (`B=3`) ran **184** dispatches of `flash_attn_ext_rdna2<256, 3, 4, 4>` in place of `flash_attn_tile` (`207 -> 23`). Eliminating `F16` KV staging writes prevented Infinity Cache weight thrashing across attention layers, cutting total active GPU kernel time by **-15.9%** (`9b_pp4_d16k`) and **-16.4%** (`27b_pp4_d16k`).

### Gate C — Full `llama-bench` 72-Row Matrix (`results/phase2/hip/*_bench.jsonl`, `r=3`, `-fa 1`)
| Model | KV | Test | P2 HIP (tok/s) | P1 HIP (tok/s) | vs P1 | P0 HIP (tok/s) | vs P0 | P0 RADV (tok/s) | vs RADV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `q8_0` | `pp512@d0` | 1693.27 | 1677.17 | +0.96% | 1634.35 | +3.60% | 1607.73 | 1.053x |
| `9b_q4kxl` | `q8_0` | `tg128@d0` | 68.44 | 67.19 | +1.86% | 65.92 | +3.83% | 73.05 | 0.937x |
| `9b_q4kxl` | `q8_0` | `pp2@d8k` | 108.60 | 103.25 | +5.18% | 99.71 | +8.91% | 72.17 | 1.505x |
| `9b_q4kxl` | `q8_0` | `pp3@d8k` | 169.60 | 158.72 | +6.86% | 154.53 | +9.75% | 109.37 | 1.551x |
| `9b_q4kxl` | `q8_0` | `pp4@d8k` | 218.32 | 204.31 | +6.86% | 192.10 | +13.65% | 136.02 | 1.605x |
| `9b_q4kxl` | `q8_0` | `pp8@d8k` | 338.23 | 326.89 | +3.47% | 283.26 | +19.40% | 190.47 | 1.776x |
| `9b_q4kxl` | `q8_0` | `tg128@d8k` | 66.10 | 65.02 | +1.65% | 64.25 | +2.88% | 69.99 | 0.944x |
| `9b_q4kxl` | `q8_0` | `pp2@d16k` | 111.72 | 110.17 | +1.40% | 109.97 | +1.59% | 66.90 | 1.670x |
| `9b_q4kxl` | `q8_0` | `pp3@d16k` | 164.59 | 146.11 | +12.65% | 145.08 | +13.45% | 95.49 | 1.724x |
| `9b_q4kxl` | `q8_0` | `pp4@d16k` | 211.94 | 191.56 | +10.64% | 181.88 | +16.52% | 117.54 | 1.803x |
| `9b_q4kxl` | `q8_0` | `pp8@d16k` | 322.99 | 309.60 | +4.32% | 270.78 | +19.28% | 210.13 | 1.537x |
| `9b_q4kxl` | `q8_0` | `tg128@d16k` | 64.40 | 63.37 | +1.63% | 62.37 | +3.24% | 67.87 | 0.949x |
| `9b_q4kxl` | `q4_0` | `pp512@d0` | 1685.37 | 1669.56 | +0.95% | 1628.09 | +3.52% | 1591.43 | 1.059x |
| `9b_q4kxl` | `q4_0` | `tg128@d0` | 68.63 | 66.84 | +2.67% | 65.87 | +4.19% | 71.14 | 0.965x |
| `9b_q4kxl` | `q4_0` | `pp2@d8k` | 109.71 | 101.47 | +8.12% | 98.61 | +11.26% | 79.07 | 1.388x |
| `9b_q4kxl` | `q4_0` | `pp3@d8k` | 170.72 | 158.94 | +7.41% | 157.43 | +8.44% | 128.07 | 1.333x |
| `9b_q4kxl` | `q4_0` | `pp4@d8k` | 222.50 | 207.59 | +7.18% | 192.71 | +15.46% | 161.56 | 1.377x |
| `9b_q4kxl` | `q4_0` | `pp8@d8k` | 344.02 | 329.57 | +4.39% | 284.10 | +21.09% | 232.15 | 1.482x |
| `9b_q4kxl` | `q4_0` | `tg128@d8k` | 67.05 | 65.34 | +2.62% | 64.18 | +4.47% | 69.52 | 0.964x |
| `9b_q4kxl` | `q4_0` | `pp2@d16k` | 114.41 | 109.43 | +4.56% | 104.21 | +9.79% | 68.18 | 1.678x |
| `9b_q4kxl` | `q4_0` | `pp3@d16k` | 167.42 | 148.16 | +13.00% | 146.14 | +14.56% | 101.57 | 1.648x |
| `9b_q4kxl` | `q4_0` | `pp4@d16k` | 217.07 | 194.06 | +11.86% | 182.08 | +19.22% | 126.97 | 1.710x |
| `9b_q4kxl` | `q4_0` | `pp8@d16k` | 329.24 | 313.59 | +4.99% | 270.75 | +21.60% | 225.53 | 1.460x |
| `9b_q4kxl` | `q4_0` | `tg128@d16k` | 65.79 | 63.87 | +3.02% | 62.99 | +4.45% | 67.66 | 0.972x |
| `9b_iq3xxs` | `q8_0` | `pp512@d0` | 2020.56 | 1989.18 | +1.58% | 1951.65 | +3.53% | 1431.18 | 1.412x |
| `9b_iq3xxs` | `q8_0` | `tg128@d0` | 87.20 | 84.86 | +2.76% | 83.91 | +3.93% | 95.87 | 0.910x |
| `9b_iq3xxs` | `q8_0` | `pp2@d8k` | 129.82 | 120.60 | +7.65% | 113.15 | +14.73% | 69.37 | 1.871x |
| `9b_iq3xxs` | `q8_0` | `pp3@d8k` | 197.51 | 185.24 | +6.62% | 180.03 | +9.71% | 107.27 | 1.841x |
| `9b_iq3xxs` | `q8_0` | `pp4@d8k` | 255.53 | 241.45 | +5.83% | 220.06 | +16.12% | 131.22 | 1.947x |
| `9b_iq3xxs` | `q8_0` | `pp8@d8k` | 403.53 | 389.46 | +3.61% | 310.91 | +29.79% | 206.48 | 1.954x |
| `9b_iq3xxs` | `q8_0` | `tg128@d8k` | 83.77 | 82.02 | +2.13% | 79.54 | +5.31% | 90.39 | 0.927x |
| `9b_iq3xxs` | `q8_0` | `pp2@d16k` | 134.75 | 133.28 | +1.10% | 132.29 | +1.86% | 68.11 | 1.978x |
| `9b_iq3xxs` | `q8_0` | `pp3@d16k` | 191.11 | 170.70 | +11.96% | 173.00 | +10.47% | 99.98 | 1.912x |
| `9b_iq3xxs` | `q8_0` | `pp4@d16k` | 247.07 | 224.27 | +10.17% | 210.14 | +17.57% | 118.73 | 2.081x |
| `9b_iq3xxs` | `q8_0` | `pp8@d16k` | 376.61 | 372.70 | +1.05% | 304.34 | +23.75% | 198.21 | 1.900x |
| `9b_iq3xxs` | `q8_0` | `tg128@d16k` | 80.59 | 79.39 | +1.51% | 79.11 | +1.87% | 86.67 | 0.930x |
| `9b_iq3xxs` | `q4_0` | `pp512@d0` | 2015.43 | 1986.11 | +1.48% | 1928.34 | +4.52% | 1443.85 | 1.396x |
| `9b_iq3xxs` | `q4_0` | `tg128@d0` | 87.70 | 84.67 | +3.57% | 84.15 | +4.21% | 95.45 | 0.919x |
| `9b_iq3xxs` | `q4_0` | `pp2@d8k` | 132.31 | 120.56 | +9.74% | 117.05 | +13.04% | 77.04 | 1.717x |
| `9b_iq3xxs` | `q4_0` | `pp3@d8k` | 202.24 | 187.59 | +7.81% | 189.42 | +6.77% | 120.36 | 1.680x |
| `9b_iq3xxs` | `q4_0` | `pp4@d8k` | 261.61 | 241.96 | +8.12% | 228.64 | +14.42% | 161.48 | 1.620x |
| `9b_iq3xxs` | `q4_0` | `pp8@d8k` | 412.25 | 390.25 | +5.64% | 319.67 | +28.96% | 249.80 | 1.650x |
| `9b_iq3xxs` | `q4_0` | `tg128@d8k` | 85.22 | 82.20 | +3.67% | 82.29 | +3.55% | 90.71 | 0.940x |
| `9b_iq3xxs` | `q4_0` | `pp2@d16k` | 136.82 | 132.59 | +3.19% | 125.36 | +9.14% | 68.87 | 1.987x |
| `9b_iq3xxs` | `q4_0` | `pp3@d16k` | 195.61 | 172.03 | +13.71% | 176.05 | +11.11% | 102.47 | 1.909x |
| `9b_iq3xxs` | `q4_0` | `pp4@d16k` | 253.58 | 228.84 | +10.81% | 214.79 | +18.06% | 121.79 | 2.082x |
| `9b_iq3xxs` | `q4_0` | `pp8@d16k` | 393.23 | 373.57 | +5.26% | 305.74 | +28.62% | 203.27 | 1.935x |
| `9b_iq3xxs` | `q4_0` | `tg128@d16k` | 83.26 | 80.85 | +2.98% | 80.51 | +3.41% | 87.14 | 0.955x |
| `27b_iq3xxs` | `q8_0` | `pp512@d0` | 606.51 | 600.36 | +1.03% | 585.44 | +3.60% | 423.42 | 1.432x |
| `27b_iq3xxs` | `q8_0` | `tg128@d0` | 31.45 | 30.69 | +2.49% | 30.69 | +2.48% | 33.40 | 0.942x |
| `27b_iq3xxs` | `q8_0` | `pp2@d8k` | 49.00 | 49.11 | -0.23% | 46.87 | +4.54% | 39.31 | 1.246x |
| `27b_iq3xxs` | `q8_0` | `pp3@d8k` | 73.23 | 70.09 | +4.48% | 70.89 | +3.30% | 56.50 | 1.296x |
| `27b_iq3xxs` | `q8_0` | `pp4@d8k` | 92.80 | 88.79 | +4.52% | 78.75 | +17.83% | 65.75 | 1.411x |
| `27b_iq3xxs` | `q8_0` | `pp8@d8k` | 138.15 | 130.24 | +6.07% | 105.65 | +30.77% | 89.75 | 1.539x |
| `27b_iq3xxs` | `q8_0` | `tg128@d8k` | 29.89 | 29.58 | +1.05% | 29.53 | +1.22% | 32.60 | 0.917x |
| `27b_iq3xxs` | `q8_0` | `pp2@d16k` | 48.94 | 49.90 | -1.92% | 49.00 | -0.12% | 37.73 | 1.297x |
| `27b_iq3xxs` | `q8_0` | `pp3@d16k` | 70.17 | 65.11 | +7.78% | 66.16 | +6.06% | 51.95 | 1.351x |
| `27b_iq3xxs` | `q8_0` | `pp4@d16k` | 89.60 | 83.29 | +7.57% | 74.61 | +20.10% | 60.93 | 1.470x |
| `27b_iq3xxs` | `q8_0` | `pp8@d16k` | 130.12 | 127.59 | +1.98% | 101.49 | +28.21% | 83.09 | 1.566x |
| `27b_iq3xxs` | `q8_0` | `tg128@d16k` | 28.64 | 28.59 | +0.18% | 28.59 | +0.19% | 30.94 | 0.926x |
| `27b_iq3xxs` | `q4_0` | `pp512@d0` | 603.59 | 597.16 | +1.08% | 584.11 | +3.33% | 414.02 | 1.458x |
| `27b_iq3xxs` | `q4_0` | `tg128@d0` | 31.44 | 30.71 | +2.37% | 30.68 | +2.45% | 32.65 | 0.963x |
| `27b_iq3xxs` | `q4_0` | `pp2@d8k` | 51.33 | 49.16 | +4.42% | 46.71 | +9.89% | 39.30 | 1.306x |
| `27b_iq3xxs` | `q4_0` | `pp3@d8k` | 74.69 | 71.67 | +4.21% | 71.33 | +4.71% | 56.45 | 1.323x |
| `27b_iq3xxs` | `q4_0` | `pp4@d8k` | 94.84 | 89.76 | +5.67% | 79.21 | +19.74% | 65.52 | 1.448x |
| `27b_iq3xxs` | `q4_0` | `pp8@d8k` | 139.55 | 135.90 | +2.69% | 105.37 | +32.44% | 76.80 | 1.817x |
| `27b_iq3xxs` | `q4_0` | `tg128@d8k` | 30.55 | 29.87 | +2.25% | 29.77 | +2.62% | 31.63 | 0.966x |
| `27b_iq3xxs` | `q4_0` | `pp2@d16k` | 51.39 | 49.54 | +3.72% | 45.77 | +12.28% | 37.42 | 1.373x |
| `27b_iq3xxs` | `q4_0` | `pp3@d16k` | 72.29 | 65.58 | +10.23% | 67.05 | +7.81% | 53.18 | 1.359x |
| `27b_iq3xxs` | `q4_0` | `pp4@d16k` | 91.87 | 81.84 | +12.26% | 75.63 | +21.47% | 63.12 | 1.455x |
| `27b_iq3xxs` | `q4_0` | `pp8@d16k` | 135.57 | 128.56 | +5.45% | 101.62 | +33.40% | 85.23 | 1.591x |
| `27b_iq3xxs` | `q4_0` | `tg128@d16k` | 29.76 | 29.19 | +1.96% | 29.16 | +2.07% | 31.04 | 0.959x |

### Gate D — Full `llama-server` MTP End-to-End Matrix (15 Prompts) & VRAM/GTT Telemetry
| Model / Draft | Case | P2 tg (tok/s) | P1 tg | vs P1 | P0 HIP tg | vs P0 | P0 RADV tg | vs RADV | P2 wall (s) | Accept (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` mtp2 | `short_greedy` | 91.03 | 90.50 | +0.59% | 90.65 | +0.43% | 99.33 | 0.916x | 2.88 | 52.2% |
| `9b_q4kxl` mtp2 | `short_temp07` | 95.53 | 89.19 | +7.11% | 89.62 | +6.59% | 105.99 | 0.901x | 2.75 | 57.6% |
| `9b_q4kxl` mtp2 | `ctx4k_greedy` | 106.20 | 97.47 | +8.96% | 94.76 | +12.07% | 99.06 | 1.072x | 6.19 | 74.0% |
| `9b_q4kxl` mtp3 | `short_greedy` | 92.84 | 92.16 | +0.75% | 88.49 | +4.92% | 101.87 | 0.911x | 2.82 | 45.7% |
| `9b_q4kxl` mtp3 | `short_temp07` | 93.49 | 82.25 | +13.67% | 82.18 | +13.77% | 102.64 | 0.911x | 2.80 | 46.1% |
| `9b_q4kxl` mtp3 | `ctx4k_greedy` | 104.11 | 101.06 | +3.02% | 95.18 | +9.39% | 99.58 | 1.045x | 6.23 | 59.5% |
| `9b_iq3xxs` mtp2 | `short_greedy` | 107.79 | 118.60 | -9.12% | 114.36 | -5.75% | 115.08 | 0.937x | 2.43 | 52.4% |
| `9b_iq3xxs` mtp2 | `short_temp07` | 106.58 | 110.00 | -3.11% | 110.25 | -3.32% | 112.86 | 0.944x | 2.46 | 51.6% |
| `9b_iq3xxs` mtp2 | `ctx4k_greedy` | 118.11 | 113.34 | +4.20% | 105.70 | +11.74% | 117.79 | 1.003x | 5.46 | 68.3% |
| `27b_iq3xxs` mtp2 | `short_greedy` | 51.79 | 49.11 | +5.45% | 50.54 | +2.46% | 48.32 | 1.072x | 5.12 | 63.8% |
| `27b_iq3xxs` mtp2 | `short_temp07` | 52.16 | 53.31 | -2.15% | 50.09 | +4.14% | 49.37 | 1.057x | 5.08 | 65.2% |
| `27b_iq3xxs` mtp2 | `ctx4k_greedy` | 51.25 | 48.66 | +5.32% | 48.15 | +6.43% | 50.90 | 1.007x | 16.01 | 68.3% |
| `27b_iq3xxs` mtp3 | `short_greedy` | 51.67 | 49.55 | +4.27% | 44.54 | +15.99% | 47.13 | 1.096x | 5.13 | 51.8% |
| `27b_iq3xxs` mtp3 | `short_temp07` | 54.33 | 56.66 | -4.12% | 43.71 | +24.29% | 44.61 | 1.218x | 4.89 | 56.5% |
| `27b_iq3xxs` mtp3 | `ctx4k_greedy` | 52.95 | 49.83 | +6.28% | 44.25 | +19.67% | 51.89 | 1.021x | 15.85 | 58.5% |

#### Phase 2 VRAM & GTT Residency (`*_vram.json`)
| Run | P2 Base VRAM | P2 Peak VRAM | P2 dVRAM | P2 dGTT | P1 Peak VRAM | P0 Peak VRAM | P2 vs P0 Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl_mtp2` | 1543.6 | 7920.0 | 6376.5 | 18.1 | 8329.6 | 8922.0 | -1002.0 |
| `9b_q4kxl_mtp3` | 1543.6 | 7920.1 | 6376.5 | 18.1 | 8226.8 | 9057.8 | -1137.7 |
| `9b_iq3xxs_mtp2` | 1539.6 | 6568.6 | 5029.0 | 46.1 | 6834.9 | 7438.9 | -870.3 |
| `27b_iq3xxs_bench_d8k16k` | 12455.7 | 14103.4 | 1647.6 | 33.1 | 14407.3 | 14979.1 | -875.7 |
| `27b_iq3xxs_mtp2` | 1529.6 | 14410.1 | 12880.5 | 18.1 | 14670.5 | 15277.0 | -866.9 |
| `27b_iq3xxs_mtp3` | 1529.6 | 14438.6 | 12908.9 | 24.1 | 14673.2 | 15482.9 | -1044.3 |


---

## Phase 3 — MMQ / Quantized Matmul & Dequantization gfx1030 Tuning

### Architectural Changes Implemented (Branch `gfx1030-optimizations`)
- **Pillar 3A: Bit-Parallel IQ Sign Negation & Conditional LDS LUT (`vecdotq.cuh`, `mmq-load-tiles.cuh`, `mmvq.cu`)**:
  - Verified that all byte entries in `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`, and `iq3s_grid` lie strictly in `[1, 62]` (`min >= 1`), making carry-free two's-complement byte negation via `ggml_cuda_iq_negate4` (`v_xad_u32` + `ggml_cuda_ksigns_byte` packed `v_perm_b32`) exact across all 256 sign patterns (`GGML_RDNA2_IQ_BITPAR=1`).
  - Added warp-cooperative LDS LUT staging (`mmvq_iq_lut_storage`) gated at `GGML_RDNA2_IQ_LDS_MIN_NCOLS=2`, avoiding LDS setup/barrier latency on single-token decode (`B=1`, preserving `90.13 tok/s`) while accelerating `B=2..8` batch verification (`p=8` `441.68 -> 487.68 tok/s` on `9b_iq3xxs`; `145.88 -> 165.91 tok/s` on `27b_iq3xxs`).
- **Pillar 3B: Context `q8_1` Activation Cache & MMVQ Occupancy/Hoisting (`common.cuh`, `ggml-cuda.cu`, `fusion.cu`, `fusion.cuh`, `mmvq.cu`)**:
  - Added per-context `q8_1` activation cache (`q8_1_cache_*`, `q8_1_capture_guard`, and output-buffer-overlap invalidation in `ggml-cuda.cu`), cutting `quantize_q8_1` dispatches by `-40/tok` on 9B (`169 -> 129/tok`) and `-80/tok` on 27B (`337 -> 257/tok`) across repeated FFN Gate+Up / Attn-QKV / O+Gate projections while preserving HIP Graph capture and replay.
  - Enabled `GGML_RDNA2_MMVQ_HOIST=1` (K-quant `B>=2` weight unpack hoist), `GGML_RDNA2_MMVQ_IQ_HOIST_B1=1` (`mmvq_dot_iq3xxs_with_y` sharing preloaded `q8_1` activations across fused `B=1` `Gate+Up`), `GGML_RDNA2_HALVE_ITERS_FACTOR=6`, and `GGML_RDNA2_MMVQ_RPB2=1` restricted to `mmvq_rdna2_simple_or_k(type)` (`9b_q4kxl` `tg128@d0`: `68.44 -> 69.22 tok/s`). Kept `GGML_RDNA2_MMVQ_FUSE_MAX_NCOLS=1`.
- **Pillar 3D: MMQ Zero-Spill Stub Fix & Hybrid Tile Geometry (`mmq.cuh`, `mmq-vec-dot.cuh`, `mmq-few.cu`, `mmq-config-rdna2.cuh`)**:
  - Replaced all 6 `NO_DEVICE_CODE;` stub sites inside `mmq.cuh`, `mmq-vec-dot.cuh` (3 sites), and `mmq-few.cu` (2 sites) with `#if defined(GGML_USE_HIP) / __builtin_trap();`, removing dead spilling stub functions from `libggml-hip.so` (`-1,299` total spills/scratch vs Phase 2).
  - Replaced uniform `(256, 2, 128, J)` in `mmq-config-rdna2.cuh` with a spill-free per-family hybrid schedule:
    - LUT-heavy types (`Q3_K`, `IQ1_S`, `IQ2_*`, `IQ3_*`): `(256, 2, 64, J)` at `J=8,16` (`494.31 tok/s` `p=16` on `9b_iq3xxs`) and `(256, 2, 128, J)` at `J>=24` (`2045.24 tok/s` `pp512`).
    - Standard / K-quant / FP4 types (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, etc.): `(128, 2, 32, J)` at `J=8,16` (`492.72 tok/s` `p=16` on `9b_q4kxl`, `+11.0%`), `(256, 2, 64, J)` at `J=24..48` (`729.37 tok/s` `p=32`), and `(256, 2, 128, 64)` at `J=64` (`1705.41 tok/s` `pp512`).
    - `GGML_TYPE_Q2_K`: `(128, 2, 32, J)` for `J=8..24`, `(256, 2, 64, 32)` for `J=32`, `(256, 2, 32, J)` for `J=40,48`, and `(512, 1, 32, 64)` for `J=64` (`0` VGPR spills across all instantiations).

### Phase 3 Controlled Ablations (`scripts/ablate_phase3.sh`, `r=5`, `-ctk q8_0 -ctv q8_0 -d 0`)
| Tag | Decision | Change Tested | `9b_q4kxl` `tg128` / `p16` / `p512` | `9b_iq3xxs` `tg128` / `p8` / `p512` | `27b_iq3xxs` `tg128` / `p8` / `p512` |
|---|---|---|---:|---:|---:|
| `p3_base` | Baseline | Untouched Phase 2 `HEAD` (`d60bd26`) | 68.07 / 443.79 / 1703.74 | 86.85 / 437.83 / 2033.75 | 31.26 / 147.19 / 607.69 |
| `p3a_bitpar_only` | Keep | Bit-parallel `v_xad_u32` + `v_perm_b32` IQ signs | - | 87.56 / 441.68 / 2057.25 | 31.59 / 145.88 / 620.05 |
| `p3a_bitpar_lds` | Gate `B>=2` | Unconditional LDS IQ LUT (regressed `B=1`, boosted `p8`) | - | 87.14 / 472.47 / 2055.94 | 31.42 / 161.97 / 618.21 |
| `p3b_fuse_q8cache` | Reject `B>=2` fuse | `FUSE_MAX_NCOLS=8` + `q8_1` cache (`p8` VGPR bloat `101..175`) | 67.96 / 441.45 / 1694.24 | 87.28 / 334.09 / 2042.53 | 31.45 / 103.03 / 616.79 |
| `p3b_q8cache_v2` | Keep | `FUSE_MAX_NCOLS=1` + `q8_1` context cache (`-40 q8/tok`) | 68.89 / 444.11 / 1700.30 | 88.84 / 480.61 / 2050.89 | 31.98 / 164.55 / 619.06 |
| `p3b_hoist` | Reject IQ hoist | Hoisting on IQ (`IQ3_XXS B=8` VGPR `60 -> 89`, `p8 -11%`) | 68.89 / 443.60 / 1702.97 | 88.92 / 438.45 / 2049.92 | 31.93 / 145.90 / 618.81 |
| `p3b_halve6` | Keep | `HALVE_ITERS_FACTOR=6` + K-quant `B>=2` hoist only | 68.88 / 443.69 / 1697.17 | - | 31.98 / 164.13 / 618.46 |
| `p3c_mall_slc` | Reject | `__builtin_nontemporal_load` (`slc=1` bypassed L2/MALL reuse) | 53.21 / 442.73 / 1702.23 | 77.38 / 451.61 / 2039.80 | 28.75 / 159.27 / 617.50 |
| `p3d_nospill` | Interim | 6 MMQ `__builtin_trap()` stubs + `Q2_K` `(128,2,64)` (`bad_mmq=14`) | - | 90.35 / 489.34 / 2060.72 | - |
| `p3b_iq_wide` | Reject `IQ_WIDE` | `nwarps=4` IQ `B=1` + `IQ_HOIST_B1` (mixed: `-0.4` 9B, `+0.3` 27B) | - | 89.95 / 486.50 / 2062.68 | 32.25 / 166.04 / 620.38 |
| `p3b_iq_hoist_only` | Keep `IQ_HOIST_B1` | `IQ_WIDE=0` + `IQ_HOIST_B1=1` (peak IQ decode) | - | 90.60 / 488.18 / 2050.78 | 32.48 / 165.80 / 618.66 |
| `p3b_rpb2` | Restrict K/simple | Global `RPB=2` at `B=1` (helped `9b_q4kxl`, hurt IQ `-1.3%`) | 69.17 / 445.54 / 1700.17 | 89.42 / 487.14 / 2040.65 | 32.01 / 165.67 / 616.94 |
| `p3d_mmq_i64_all` | Interim | Uniform `(256, 2, 64, J)` + K/simple `RPB2` (`bad_mmq=8`, `p512 -15%`) | 69.20 / 473.32 / 1534.98 | 89.74 / 487.84 / 1738.62 | 32.35 / 165.73 / 506.81 |
| `p3d_mmq_i32_short` | Interim | `I=32` `J<=24`, `I=64` `J=32..48`, `I=128` `J=64` (`bad_mmq=4`) | 69.26 / 492.50 / 1704.80 | 90.09 / 487.77 / 2044.38 | 32.35 / 165.88 / 617.42 |
| `p3d_mmq_hybrid` | Final | Per-family `I=32/64/128` + `Q2_K J=64` `(512,1,32)` (`bad_mmq=0`) | 69.27 / 492.72 / 1705.41 | 90.13 / 487.68 / 2045.24 | 32.35 / 165.91 / 617.61 |

### Gate A — Wave32, Scratch, VGPR & Occupancy Audit (`results/phase3/gate_ab/hip_phase3_kernels.json`)
- Audited **7,909** unique kernels across **143** HSACOs: `non_wave32_count = 0`, total spill/scratch kernels = **1,897** (Phase 2: **3,196**, Phase 0: **3,470**; **-1,299** vs Phase 2, **-1,573** vs Phase 0).

| Kernel Family | P3 Total (Live) | P3 Spills / Scratch | P2 Spills / Scratch | P0 Spills / Scratch |
|---|---:|---:|---:|---:|
| `mul_mat_vec_q` | 323 (277 live) | 0 | 0 | 0 |
| `mul_mat_q` | 1,760 (528 live) | 0 | 1,246 | 1,246 |
| `mul_mat_q_few` | 53 | 0 | 53 | 53 |
| `flash_attn_tile` / `ext_vec` / `ext_rdna2` | 765 | 0 | 0 | 274 |

### Gate B — Correctness, Perplexity & KL Divergence (`results/phase3/gate_ab/`)
| Check | Phase 3 Result | Reference Baseline | Status |
|---|---|---|---|
| `test-backend-ops -o FLASH_ATTN_EXT` | 4466/4466 passed (`ROCm0`) | 4466/4466 | PASS |
| `test-backend-ops -o MUL_MAT` | 2845/2845 passed (`ROCm0`) | 2845/2845 | PASS |
| `test-backend-ops -o MUL_MAT_ID` | 1099/1099 passed (`ROCm0`) | 1099/1099 | PASS |
| `test-backend-ops -o RMS_NORM` | 121/121 passed (`ROCm0`) | 121/121 | PASS |
| `test-backend-ops -o SOFT_MAX` | 241/241 passed (`ROCm0`) | 241/241 | PASS |
| `test-backend-ops -o GATED_DELTA_NET` | 94/94 passed (`ROCm0`) | 94/94 | PASS |
| `test-backend-ops -o SSM_CONV` | 75/75 passed (`ROCm0`) | 75/75 | PASS |
| WikiText-2 6-chunk `9b_q4kxl` (`-ub 512`) | `Mean KLD = 0.000000 +/- 0.000000`, `Max KLD = 0.000054`, `Same top p = 100.000 +/- 0.000 %` | `results/phase0/gate_ab/9b_q4kxl_base.logits` | PASS |
| WikiText-2 6-chunk `9b_q4kxl` (`-b 16 -ub 4`) | `Mean KLD = 0.000591 +/- 0.000065`, `RMS dp = 0.635 +/- 0.089 %`, `Same top p = 99.085 +/- 0.244 %` | `results/phase0/gate_ab/9b_q4kxl_base.logits` | PASS |
| WikiText-2 6-chunk `9b_iq3xxs` (`-ub 512`) | `PPL = 8.0638 +/- 0.52629` | Phase 0 `8.0638 +/- 0.52629` | Exact match |
| WikiText-2 6-chunk `27b_iq3xxs` (`-ub 512`) | `PPL = 6.7556 +/- 0.43297` | Phase 0 `6.7556 +/- 0.43297` | Exact match |

### `rocprofv3 --kernel-trace` Verification (`results/phase3/rocprof/phase3_rocprof_summary.json`, No `-i pmc`)
| Workload | P3 Active (ms) | P2 Active (ms) | vs P2 Active | P3 Kernels/Pass | P3 `quantize_q8_1` (cnt / ms) | P3 `MMVQ` (ms) | P3 `MMQ` (cnt / ms) | Scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_tg16_d0` | 12.928 | 13.240 | -2.36% | 779.0 | 129.0 / 0.152 | 11.440 | 0 / 0.000 | 0 |
| `9b_tg16_d16k` | 13.839 | 14.022 | -1.31% | 778.0 | 129.0 / 0.155 | 11.447 | 0 / 0.000 | 0 |
| `9b_iq3_tg16_d0` | 9.623 | - | - | 779.0 | 129.0 / 0.155 | 8.165 | 0 / 0.000 | 0 |
| `27b_tg16_d0` | 28.070 | 28.646 | -2.01% | 1,546.0 | 257.0 / 0.311 | 24.635 | 0 / 0.000 | 0 |
| `27b_tg16_d16k` | 31.098 | 32.170 | -3.33% | 1,545.0 | 257.0 / 0.315 | 24.612 | 0 / 0.000 | 0 |
| `9b_pp16_d0` | 31.159 | - | - | 1,151.0 | 200.0 / 0.416 | 1.894 | 197 / 17.918 | 0 |
| `9b_iq3_pp16_d0` | 31.401 | - | - | 1,151.0 | 200.0 / 0.411 | 1.560 | 197 / 18.574 | 0 |
| `27b_pp16_d0` | 91.739 | - | - | 2,303.0 | 400.0 / 0.871 | 1.988 | 397 / 56.984 | 0 |

- **`9b_mtp2_server` req2 (`rocprofv3`)**: Total dispatches dropped from **33,161** (`531.95 ms` GPU active, `902.77 ms` wall) in Phase 2 down to **29,717** (**478.82 ms** GPU active, **-10.0%**, **675.27 ms** wall, **-25.2%**), with `Quantize Q8_1` dispatches cut from **5,768** (**8.45 ms**) to **3,688** (**4.85 ms**, **-42.6%** time) and `MMVQ` down from **393.92 ms** to **381.14 ms** alongside HIP Graph capture/replay (`hipStreamBeginCapture: 9`, `hipGraphLaunch: 213`).

### Gate C — Full `llama-bench` 72-Row Matrix (`results/phase3/hip/*_bench.jsonl`, `r=3`, `-fa 1`)
| Model | KV | Test | P3 HIP (tok/s) | P2 HIP (tok/s) | vs P2 | P0 HIP (tok/s) | vs P0 | P0 RADV (tok/s) | vs RADV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `q8_0` | `pp512@d0` | 1695.25 +/- 18.85 | 1693.27 | +0.12% | 1634.35 | +3.73% | 1607.73 | 1.054x |
| `9b_q4kxl` | `q8_0` | `tg128@d0` | 69.22 +/- 0.03 | 68.44 | +1.14% | 65.92 | +5.00% | 73.05 | 0.948x |
| `9b_q4kxl` | `q8_0` | `pp2@d8k` | 111.56 +/- 15.45 | 108.60 | +2.73% | 99.71 | +11.89% | 72.17 | 1.546x |
| `9b_q4kxl` | `q8_0` | `pp3@d8k` | 175.23 +/- 8.55 | 169.60 | +3.32% | 154.53 | +13.40% | 109.37 | 1.602x |
| `9b_q4kxl` | `q8_0` | `pp4@d8k` | 225.66 +/- 11.78 | 218.32 | +3.36% | 192.10 | +17.47% | 136.02 | 1.659x |
| `9b_q4kxl` | `q8_0` | `pp8@d8k` | 348.17 +/- 11.99 | 338.23 | +2.94% | 283.26 | +22.91% | 190.47 | 1.828x |
| `9b_q4kxl` | `q8_0` | `tg128@d8k` | 66.93 +/- 0.04 | 66.10 | +1.26% | 64.25 | +4.17% | 69.99 | 0.956x |
| `9b_q4kxl` | `q8_0` | `pp2@d16k` | 115.58 +/- 6.93 | 111.72 | +3.46% | 109.97 | +5.10% | 66.90 | 1.728x |
| `9b_q4kxl` | `q8_0` | `pp3@d16k` | 170.95 +/- 7.51 | 164.59 | +3.86% | 145.08 | +17.84% | 95.49 | 1.790x |
| `9b_q4kxl` | `q8_0` | `pp4@d16k` | 219.75 +/- 9.46 | 211.94 | +3.69% | 181.88 | +20.82% | 117.54 | 1.870x |
| `9b_q4kxl` | `q8_0` | `pp8@d16k` | 331.56 +/- 10.69 | 322.99 | +2.66% | 270.78 | +22.45% | 210.13 | 1.578x |
| `9b_q4kxl` | `q8_0` | `tg128@d16k` | 65.07 +/- 0.05 | 64.40 | +1.04% | 62.37 | +4.32% | 67.87 | 0.959x |
| `9b_q4kxl` | `q4_0` | `pp512@d0` | 1687.60 +/- 18.82 | 1685.37 | +0.13% | 1628.09 | +3.66% | 1591.43 | 1.060x |
| `9b_q4kxl` | `q4_0` | `tg128@d0` | 69.39 +/- 0.04 | 68.63 | +1.11% | 65.87 | +5.34% | 71.14 | 0.975x |
| `9b_q4kxl` | `q4_0` | `pp2@d8k` | 112.89 +/- 15.95 | 109.71 | +2.90% | 98.61 | +14.49% | 79.07 | 1.428x |
| `9b_q4kxl` | `q4_0` | `pp3@d8k` | 177.32 +/- 7.83 | 170.72 | +3.86% | 157.43 | +12.63% | 128.07 | 1.385x |
| `9b_q4kxl` | `q4_0` | `pp4@d8k` | 228.22 +/- 11.56 | 222.50 | +2.57% | 192.71 | +18.43% | 161.56 | 1.413x |
| `9b_q4kxl` | `q4_0` | `pp8@d8k` | 353.68 +/- 12.12 | 344.02 | +2.81% | 284.10 | +24.49% | 232.15 | 1.523x |
| `9b_q4kxl` | `q4_0` | `tg128@d8k` | 67.91 +/- 0.04 | 67.05 | +1.28% | 64.18 | +5.81% | 69.52 | 0.977x |
| `9b_q4kxl` | `q4_0` | `pp2@d16k` | 118.36 +/- 6.74 | 114.41 | +3.45% | 104.21 | +13.58% | 68.18 | 1.736x |
| `9b_q4kxl` | `q4_0` | `pp3@d16k` | 174.36 +/- 8.12 | 167.42 | +4.15% | 146.14 | +19.31% | 101.57 | 1.717x |
| `9b_q4kxl` | `q4_0` | `pp4@d16k` | 223.83 +/- 10.33 | 217.07 | +3.11% | 182.08 | +22.93% | 126.97 | 1.763x |
| `9b_q4kxl` | `q4_0` | `pp8@d16k` | 340.18 +/- 11.84 | 329.24 | +3.32% | 270.75 | +25.64% | 225.53 | 1.508x |
| `9b_q4kxl` | `q4_0` | `tg128@d16k` | 66.61 +/- 0.04 | 65.79 | +1.24% | 62.99 | +5.75% | 67.66 | 0.984x |
| `9b_iq3xxs` | `q8_0` | `pp512@d0` | 2032.88 +/- 24.29 | 2020.56 | +0.61% | 1951.65 | +4.16% | 1431.18 | 1.420x |
| `9b_iq3xxs` | `q8_0` | `tg128@d0` | 90.15 +/- 0.09 | 87.20 | +3.37% | 83.91 | +7.44% | 95.87 | 0.940x |
| `9b_iq3xxs` | `q8_0` | `pp2@d8k` | 134.32 +/- 22.77 | 129.82 | +3.46% | 113.15 | +18.71% | 69.37 | 1.936x |
| `9b_iq3xxs` | `q8_0` | `pp3@d8k` | 212.97 +/- 12.99 | 197.51 | +7.83% | 180.03 | +18.30% | 107.27 | 1.985x |
| `9b_iq3xxs` | `q8_0` | `pp4@d8k` | 273.26 +/- 16.08 | 255.53 | +6.94% | 220.06 | +24.18% | 131.22 | 2.083x |
| `9b_iq3xxs` | `q8_0` | `pp8@d8k` | 450.05 +/- 21.23 | 403.53 | +11.53% | 310.91 | +44.75% | 206.48 | 2.180x |
| `9b_iq3xxs` | `q8_0` | `tg128@d8k` | 86.36 +/- 0.10 | 83.77 | +3.10% | 79.54 | +8.57% | 90.39 | 0.955x |
| `9b_iq3xxs` | `q8_0` | `pp2@d16k` | 139.62 +/- 10.43 | 134.75 | +3.62% | 132.29 | +5.54% | 68.11 | 2.050x |
| `9b_iq3xxs` | `q8_0` | `pp3@d16k` | 205.95 +/- 11.92 | 191.11 | +7.76% | 173.00 | +19.04% | 99.98 | 2.060x |
| `9b_iq3xxs` | `q8_0` | `pp4@d16k` | 263.14 +/- 14.35 | 247.07 | +6.50% | 210.14 | +25.22% | 118.73 | 2.216x |
| `9b_iq3xxs` | `q8_0` | `pp8@d16k` | 419.78 +/- 19.40 | 376.61 | +11.46% | 304.34 | +37.93% | 198.21 | 2.118x |
| `9b_iq3xxs` | `q8_0` | `tg128@d16k` | 83.16 +/- 0.11 | 80.59 | +3.18% | 79.11 | +5.11% | 86.67 | 0.959x |
| `9b_iq3xxs` | `q4_0` | `pp512@d0` | 2029.00 +/- 24.14 | 2015.43 | +0.67% | 1928.34 | +5.22% | 1443.85 | 1.405x |
| `9b_iq3xxs` | `q4_0` | `tg128@d0` | 90.53 +/- 0.08 | 87.70 | +3.23% | 84.15 | +7.57% | 95.45 | 0.948x |
| `9b_iq3xxs` | `q4_0` | `pp2@d8k` | 136.89 +/- 23.30 | 132.31 | +3.46% | 117.05 | +16.96% | 77.04 | 1.777x |
| `9b_iq3xxs` | `q4_0` | `pp3@d8k` | 216.90 +/- 13.21 | 202.24 | +7.25% | 189.42 | +14.50% | 120.36 | 1.802x |
| `9b_iq3xxs` | `q4_0` | `pp4@d8k` | 276.78 +/- 16.15 | 261.61 | +5.80% | 228.64 | +21.05% | 161.48 | 1.714x |
| `9b_iq3xxs` | `q4_0` | `pp8@d8k` | 455.70 +/- 24.58 | 412.25 | +10.54% | 319.67 | +42.55% | 249.80 | 1.824x |
| `9b_iq3xxs` | `q4_0` | `tg128@d8k` | 87.80 +/- 0.07 | 85.22 | +3.03% | 82.29 | +6.69% | 90.71 | 0.968x |
| `9b_iq3xxs` | `q4_0` | `pp2@d16k` | 144.20 +/- 10.03 | 136.82 | +5.40% | 125.36 | +15.03% | 68.87 | 2.094x |
| `9b_iq3xxs` | `q4_0` | `pp3@d16k` | 209.98 +/- 14.01 | 195.61 | +7.35% | 176.05 | +19.27% | 102.47 | 2.049x |
| `9b_iq3xxs` | `q4_0` | `pp4@d16k` | 268.72 +/- 15.19 | 253.58 | +5.97% | 214.79 | +25.11% | 121.79 | 2.206x |
| `9b_iq3xxs` | `q4_0` | `pp8@d16k` | 435.28 +/- 20.27 | 393.23 | +10.69% | 305.74 | +42.37% | 203.27 | 2.141x |
| `9b_iq3xxs` | `q4_0` | `tg128@d16k` | 85.92 +/- 0.08 | 83.26 | +3.20% | 80.51 | +6.71% | 87.14 | 0.986x |
| `27b_iq3xxs` | `q8_0` | `pp512@d0` | 616.42 +/- 2.13 | 606.51 | +1.63% | 585.44 | +5.29% | 423.42 | 1.456x |
| `27b_iq3xxs` | `q8_0` | `tg128@d0` | 32.37 +/- 0.02 | 31.45 | +2.91% | 30.69 | +5.46% | 33.40 | 0.969x |
| `27b_iq3xxs` | `q8_0` | `pp2@d8k` | 51.54 +/- 4.08 | 49.00 | +5.19% | 46.87 | +9.97% | 39.31 | 1.311x |
| `27b_iq3xxs` | `q8_0` | `pp3@d8k` | 78.47 +/- 3.53 | 73.23 | +7.15% | 70.89 | +10.69% | 56.50 | 1.389x |
| `27b_iq3xxs` | `q8_0` | `pp4@d8k` | 99.70 +/- 3.96 | 92.80 | +7.44% | 78.75 | +26.60% | 65.75 | 1.516x |
| `27b_iq3xxs` | `q8_0` | `pp8@d8k` | 156.00 +/- 4.83 | 138.15 | +12.92% | 105.65 | +47.66% | 89.75 | 1.738x |
| `27b_iq3xxs` | `q8_0` | `tg128@d8k` | 30.80 +/- 0.02 | 29.89 | +3.03% | 29.53 | +4.29% | 32.60 | 0.945x |
| `27b_iq3xxs` | `q8_0` | `pp2@d16k` | 51.35 +/- 2.26 | 48.94 | +4.93% | 49.00 | +4.80% | 37.73 | 1.361x |
| `27b_iq3xxs` | `q8_0` | `pp3@d16k` | 75.40 +/- 3.05 | 70.17 | +7.44% | 66.16 | +13.96% | 51.95 | 1.452x |
| `27b_iq3xxs` | `q8_0` | `pp4@d16k` | 94.89 +/- 3.94 | 89.60 | +5.91% | 74.61 | +27.19% | 60.93 | 1.557x |
| `27b_iq3xxs` | `q8_0` | `pp8@d16k` | 145.51 +/- 3.96 | 130.12 | +11.84% | 101.49 | +43.38% | 83.09 | 1.751x |
| `27b_iq3xxs` | `q8_0` | `tg128@d16k` | 29.49 +/- 0.02 | 28.64 | +2.94% | 28.59 | +3.13% | 30.94 | 0.953x |
| `27b_iq3xxs` | `q4_0` | `pp512@d0` | 614.82 +/- 2.34 | 603.59 | +1.86% | 584.11 | +5.26% | 414.02 | 1.485x |
| `27b_iq3xxs` | `q4_0` | `tg128@d0` | 32.44 +/- 0.02 | 31.44 | +3.21% | 30.68 | +5.74% | 32.65 | 0.994x |
| `27b_iq3xxs` | `q4_0` | `pp2@d8k` | 53.21 +/- 3.98 | 51.33 | +3.66% | 46.71 | +13.91% | 39.30 | 1.354x |
| `27b_iq3xxs` | `q4_0` | `pp3@d8k` | 78.84 +/- 3.83 | 74.69 | +5.57% | 71.33 | +10.53% | 56.45 | 1.397x |
| `27b_iq3xxs` | `q4_0` | `pp4@d8k` | 101.21 +/- 4.18 | 94.84 | +6.72% | 79.21 | +27.78% | 65.52 | 1.545x |
| `27b_iq3xxs` | `q4_0` | `pp8@d8k` | 160.11 +/- 4.91 | 139.55 | +14.73% | 105.37 | +51.95% | 76.80 | 2.085x |
| `27b_iq3xxs` | `q4_0` | `tg128@d8k` | 31.51 +/- 0.02 | 30.55 | +3.17% | 29.77 | +5.87% | 31.63 | 0.996x |
| `27b_iq3xxs` | `q4_0` | `pp2@d16k` | 53.13 +/- 2.75 | 51.39 | +3.40% | 45.77 | +16.10% | 37.42 | 1.420x |
| `27b_iq3xxs` | `q4_0` | `pp3@d16k` | 76.17 +/- 3.27 | 72.29 | +5.37% | 67.05 | +13.60% | 53.18 | 1.432x |
| `27b_iq3xxs` | `q4_0` | `pp4@d16k` | 97.67 +/- 3.82 | 91.87 | +6.31% | 75.63 | +29.13% | 63.12 | 1.547x |
| `27b_iq3xxs` | `q4_0` | `pp8@d16k` | 152.00 +/- 4.42 | 135.57 | +12.12% | 101.62 | +49.57% | 85.23 | 1.783x |
| `27b_iq3xxs` | `q4_0` | `tg128@d16k` | 30.62 +/- 0.02 | 29.76 | +2.88% | 29.16 | +5.01% | 31.04 | 0.986x |

#### Supplementary Short-Prompt Comparison (`p=16..64`, `d=0`, `q8_0/q8_0`)
| Model | Test | P3 HIP `-r 3` (tok/s) | P3 Hybrid `-r 5` (tok/s) | RADV Vulkan Ref `-r 3` (tok/s) | P3 `-r 3` vs RADV |
|---|---|---:|---:|---:|---:|
| `9b_q4kxl` | `pp16@d0` | 480.40 +/- 34.82 | 492.72 | 276.45 +/- 0.45 | 1.738x |
| `9b_q4kxl` | `pp24@d0` | 617.01 +/- 9.59 | 617.71 | 403.44 +/- 0.53 | 1.529x |
| `9b_q4kxl` | `pp32@d0` | 730.07 +/- 10.83 | 729.37 | 563.02 +/- 0.72 | 1.297x |
| `9b_q4kxl` | `pp64@d0` | 920.23 +/- 10.45 | 920.12 | 952.02 +/- 0.69 | 0.967x |
| `9b_iq3xxs` | `pp16@d0` | 482.78 +/- 37.14 | 494.31 | 330.26 +/- 0.30 | 1.462x |
| `9b_iq3xxs` | `pp24@d0` | 657.88 +/- 12.23 | 657.61 | 489.86 +/- 0.65 | 1.343x |
| `9b_iq3xxs` | `pp32@d0` | 802.40 +/- 13.90 | 800.31 | 696.39 +/- 1.01 | 1.152x |
| `9b_iq3xxs` | `pp64@d0` | 1153.31 +/- 18.14 | 1151.85 | 990.69 +/- 0.72 | 1.164x |
| `27b_iq3xxs` | `pp16@d0` | 168.62 +/- 4.53 | 169.94 | 111.37 +/- 0.03 | 1.514x |
| `27b_iq3xxs` | `pp24@d0` | 232.67 +/- 1.63 | 232.86 | 163.84 +/- 0.13 | 1.420x |
| `27b_iq3xxs` | `pp32@d0` | 281.82 +/- 2.27 | 282.11 | 226.06 +/- 0.83 | 1.247x |
| `27b_iq3xxs` | `pp64@d0` | 392.30 +/- 2.00 | 392.21 | 325.93 +/- 0.23 | 1.204x |

### Gate D — Full `llama-server` MTP End-to-End Matrix (15 Prompts) & VRAM/GTT Telemetry
| Model / Draft | Case | P3 pp (tok/s) | P3 tg (tok/s) | P2 tg | vs P2 | P0 HIP tg | vs P0 | P0 RADV tg | vs RADV | P3 wall (s) | Accept (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` mtp2 | `short_greedy` | 866.71 | 99.20 | 91.03 | +8.97% | 90.65 | +9.43% | 99.33 | 0.999x | 2.65 | 57.6% |
| `9b_q4kxl` mtp2 | `short_temp07` | 870.11 | 97.83 | 95.53 | +2.42% | 89.62 | +9.16% | 105.99 | 0.923x | 2.69 | 55.8% |
| `9b_q4kxl` mtp2 | `ctx4k_greedy` | 1543.63 | 106.39 | 106.20 | +0.18% | 94.76 | +12.27% | 99.06 | 1.074x | 6.19 | 69.4% |
| `9b_q4kxl` mtp3 | `short_greedy` | 865.38 | 103.01 | 92.84 | +10.95% | 88.49 | +16.41% | 101.87 | 1.011x | 2.56 | 51.5% |
| `9b_q4kxl` mtp3 | `short_temp07` | 868.76 | 95.66 | 93.49 | +2.32% | 82.18 | +16.40% | 102.64 | 0.932x | 2.75 | 45.1% |
| `9b_q4kxl` mtp3 | `ctx4k_greedy` | 1543.90 | 110.16 | 104.11 | +5.81% | 95.18 | +15.75% | 99.58 | 1.106x | 6.13 | 61.5% |
| `9b_iq3xxs` mtp2 | `short_greedy` | 1044.96 | 113.21 | 107.79 | +5.03% | 114.36 | -1.01% | 115.08 | 0.984x | 2.32 | 49.8% |
| `9b_iq3xxs` mtp2 | `short_temp07` | 1054.28 | 112.99 | 106.58 | +6.02% | 110.25 | +2.49% | 112.86 | 1.001x | 2.32 | 49.8% |
| `9b_iq3xxs` mtp2 | `ctx4k_greedy` | 1820.13 | 123.35 | 118.11 | +4.44% | 105.70 | +16.70% | 117.79 | 1.047x | 5.28 | 65.5% |
| `27b_iq3xxs` mtp2 | `short_greedy` | 373.11 | 53.00 | 51.79 | +2.33% | 50.54 | +4.86% | 48.32 | 1.097x | 5.00 | 60.2% |
| `27b_iq3xxs` mtp2 | `short_temp07` | 374.43 | 54.88 | 52.16 | +5.22% | 50.09 | +9.58% | 49.37 | 1.112x | 4.83 | 64.4% |
| `27b_iq3xxs` mtp2 | `ctx4k_greedy` | 570.71 | 54.40 | 51.25 | +6.14% | 48.15 | +12.97% | 50.90 | 1.069x | 15.39 | 68.3% |
| `27b_iq3xxs` mtp3 | `short_greedy` | 372.59 | 52.06 | 51.67 | +0.76% | 44.54 | +16.87% | 47.13 | 1.105x | 5.09 | 47.5% |
| `27b_iq3xxs` mtp3 | `short_temp07` | 373.24 | 57.98 | 54.33 | +6.72% | 43.71 | +32.65% | 44.61 | 1.300x | 4.59 | 56.9% |
| `27b_iq3xxs` mtp3 | `ctx4k_greedy` | 570.04 | 56.28 | 52.95 | +6.27% | 44.25 | +27.18% | 51.89 | 1.085x | 15.28 | 58.5% |

#### Phase 3 VRAM & GTT Residency (`*_vram.json`)
| Run | P3 Base VRAM | P3 Peak VRAM | P3 dVRAM | P3 dGTT | P2 Peak VRAM | P0 Peak VRAM | P3 vs P0 Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl_mtp2` | 1059.9 | 7439.7 | 6379.8 | 18.1 | 7920.0 | 8922.0 | -1482.3 |
| `9b_q4kxl_mtp3` | 1059.9 | 7448.2 | 6388.3 | 18.1 | 7920.1 | 9057.8 | -1609.6 |
| `9b_iq3xxs_mtp2` | 1059.9 | 5817.1 | 4757.2 | 18.1 | 6568.6 | 7438.9 | -1621.8 |
| `27b_iq3xxs_bench_d8k16k` | 11973.9 | 13610.8 | 1636.9 | 18.1 | 14103.4 | 14979.1 | -1368.3 |
| `27b_iq3xxs_mtp2` | 1059.9 | 13692.8 | 12632.9 | 20.1 | 14410.1 | 15277.0 | -1584.2 |
| `27b_iq3xxs_mtp3` | 1059.9 | 13696.8 | 12636.9 | 20.1 | 14438.6 | 15482.9 | -1786.1 |


---
## Phase 4 — Native `v_dot8_i32_i4` / `v_dot8_u32_u4` (8-Way INT4 Dot Product) & `pp64` Grid Saturation
### Architectural Changes Implemented (Branch `gfx1030-optimizations`)
- **GFX1030 `v_dot8` Device Intrinsics (`ggml/src/ggml-cuda/common.cuh`)**:
  - Defined `GGML_HIP_DOT8_AVAILABLE` for RDNA2/3/4 HIP targets alongside `ggml_cuda_sdot8` (`__builtin_amdgcn_sdot8`), `ggml_cuda_udot8` (`__builtin_amdgcn_udot8`), and `ggml_hip_pack_u8_pair_to_u4` (exact XOR-`0x80808080u` bias plus nibble-plane packing transforming `int8_t` pairs `(y_lo, y_hi)` into high/low 4-bit unsigned planes `yh`, `yl`). Verified bit-exact across all `16 x 256` `(w, y)` combinations.
- **Pillar 4A (Kept): Lossless `v_dot8_u32_u4` Inner Loop for `Q4_0` / `Q4_1` FlashAttention (`ggml/src/ggml-cuda/fattn-rdna2.cuh`)**:
  - Under `GGML_RDNA2_FA_DOT8 = 1`, `flash_attn_ext_rdna2` packs `Q_i32[jc0][0..7]` into 4-bit unsigned planes once in the kernel prologue (`O(1)` amortized across up to `16,384` KV rows, `0` extra VGPRs), replacing `12` per-block weight nibble-unpack VALU ops + `2 * 4` `v_dot4` ops with `4` `sw` `udot8` + `4` `uhi` `udot8` + `4` `ulo` `udot8` (`v_dot8_u32_u4`), reconstructable identically via `((uhi << 4) + ulo) - (sw << 7)` (`sw <= 480`, `sw << 7 <= 61,440`).
  - Hardware ISA verified on `fattn-vec-instance-q4_0-q4_0.cu.o`: `192` (`cpw=1`) / `448` (`cpw=3`) `v_dot8_u32_u4` instructions, `0` `v_dot4`, identical VGPRs (`88..156`), `0` spills.
- **Pillar 4D (Kept): RDNA2 80-CU Small-Grid `J=32` Saturation Heuristic (`ggml/src/ggml-cuda/mmq.cu`)**:
  - On HIP `gfx1030`, `info.devices[id].nsm` reports **40** WGPs (**80** physical CUs) and `stream_k` is `false` for all RDNA2 MMQ configs. Stepping `J` from `32` (`I=64`) to `64` (`I=128`) at `ncols ~ 64` (`pp64`) dropped `2048..6144`-row dense projection grids to `16..48` threadblocks, leaving `40%..80%` of the 80 physical CUs idle while `Gate+Up` (`ne01=12288`, `192` blocks) and `IQ3_XXS` (`I=128` at both `J=32` and `J=64`) already saturated CUs.
  - Added a host guard in `ggml_cuda_mul_mat_q` (`!ids && GGML_CUDA_CC_IS_RDNA2(cc) && J_best == 64`): when `ntiles64 < 2 * nsm` and `cfg32.I < cfg64.I` fits in LDS, keep `J_best = 32` (`4x` blocks for small tensors while leaving large `Gate+Up` and `pp512` at `J=64`). Flipped `9b_q4kxl pp64@d0` from `0.967x` RADV (Phase 3) to `1.005x` (`r=3`) / `1.011x` (`r=5` vs `p4_base`).
- **Rejected `v_dot8` Candidates & Microarchitectural Asymmetry Analysis**:
  - *Why `v_dot8` only pays off with prologue amortization (`O(1)` vs `O(K)`)*: `v_dot8_u32_u4` executes at the same 1-op/cycle SIMD32 rate as `v_dot4_i32_i8` on RDNA2, so lossless 8-bit `Q8_1` activation decomposition requires `2x` dot ops plus weight-sum compensation `sw`. Lifting nibble packing into an `O(1)` prologue across `16k` KV tokens (`fattn-rdna2`) wins, whereas redoing packing + `sw` per row or inside short `K_vram=64` tiles adds more VALU/LDS/wait cycles than unpacking 4-bit nibbles saves.
  - **`p4a_fa_sdot8` (`GGML_RDNA2_FA_DOT8 = 2`, rejected)**: Quantizing `Q` to `[-119, +119]` (`119+8 = 127`) allowed single-pass signed `v_dot8_i32_i4`, trimming FA VGPRs slightly (`119->111` at `D=256,cpw=2`), **but** exceeded the Gate B quality limit on `9b_q4kxl -ctk q4_0 -ctv q4_0` (`Mean KLD = 0.001653 +/- 0.000078 > 0.001`, `99.0% KLD = 0.011082 > 0.01`, `Same top p = 98.301%`) and regressed `9b_iq3xxs pp3..8@d8k` by `-2.38%..-4.23%`.
  - **`p4b_mmvq_dot8_all` (`GGML_RDNA2_MMVQ_DOT8 = 1`, rejected)**: Packing `Q8_1` and computing `sw` inside the MMVQ K-loop bloated `Q4_K B=8` VGPRs `104 -> 114` (dropping Wave32 occupancy `56.2% -> 50.0%`), regressing `9b_q4kxl pp8@d0` by `-4.82%` (`366.25 -> 348.59 tok/s`) and `tg128@d0` by `-0.17%`; reverted `vecdotq.cuh` and `mmvq.cu`.
  - **`p4c_mmq_udot8` (`GGML_RDNA2_MMQ_DOT8 = 1`, rejected)**: Unconstrained `Q4_K` at `J=64` (`I=128`, already `253/256` VGPRs in baseline) hit Gate A `bad_mmq=4` register spills (`vgpr=256`, `54..84` spills, `220..340 B` scratch). Adding a `(type, J)` guard (`Q4_K` `16<=J<=48`) cleared Gate A with `0` spills and lower VGPRs (`137->135` at `J=16`, `175->174` at `J=32`), **but** regressed `9b_q4kxl` `pp16/24/32` by `-17.52% / -13.30% / -14.85%`. Disassembly proved `udot8` + cooperative `tile_y` nibble packing + `x_sw` LDS reads/waits increased total instructions by `+21%..+34%` (`804->1078` at `J=16`) and `s_waitcnt` counts from `37..38` to `84..85`; reverted `mmq.cuh`, `mmq-load-tiles.cuh`, and `mmq-vec-dot.cuh`.

### `gfx1030` ISA Disassembly & Kernel Resource Comparison
| Variant / File | Kernel | `v_dot8_u32_u4` | `v_dot4` | `ds_bpermute` | `ds_read` / `ds_write` | `s_waitcnt` | Total Insns | VGPR | Occ (%) | Spill |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `p4a_fa_udot8` (final) | `flash_attn_ext_rdna2<256, 1, 4, 4, q4_0, false>` | 192 | 0 | 17 | 40 / 25 | 160 | 4097 | 88 | 37.5% | 0 |
| `p4a_fa_udot8` (final) | `flash_attn_ext_rdna2<256, 1, 6, 6, q4_0, false>` | 192 | 0 | 17 | 40 / 20 | 155 | 4034 | 89 | 56.2% | 0 |
| `p4a_fa_udot8` (final) | `flash_attn_ext_rdna2<256, 3, 4, 4, q4_0, false>` | 448 | 0 | 51 | 46 / 33 | 174 | 5908 | 156 | 37.5% | 0 |
| `dot4` baseline (final) | `mul_mat_q<Q4_K J=16>` | 0 | 128 | 0 | 90 / 14 | 37 | 804 | 137 | 37.5% | 0 |
| `p4c_mmq_udot8` (rejected) | `mul_mat_q<Q4_K J=16>` | 136 | 0 | 16 | 92 / 30 | 85 | 1078 | 135 | 37.5% | 0 |
| `dot4` baseline (final) | `mul_mat_q<Q4_K J=24>` | 0 | 192 | 0 | 84 / 16 | 38 | 1001 | 149 | 25.0% | 0 |
| `p4c_mmq_udot8` (rejected) | `mul_mat_q<Q4_K J=24>` | 200 | 0 | 16 | 87 / 30 | 84 | 1257 | 148 | 25.0% | 0 |
| `dot4` baseline (final) | `mul_mat_q<Q4_K J=32>` | 0 | 256 | 0 | 103 / 18 | 38 | 1178 | 175 | 25.0% | 0 |
| `p4c_mmq_udot8` (rejected) | `mul_mat_q<Q4_K J=32>` | 264 | 0 | 16 | 106 / 30 | 84 | 1423 | 174 | 25.0% | 0 |
| `dot4` baseline (final) | `mul_mat_q<Q4_K J=64>` | 0 | 1024 | 0 | 207 / 31 | 145 | 3300 | 253 | 25.0% | 0 |

### Phase 4 Controlled Ablations (`scripts/ablate_phase4.sh`, `r=5`, Same-Session vs `p4_base` `5604bd7`)
| Tag | Decision | Change Tested | `9b_q4kxl` `q4kv` (`pp3@d8k` / `tg128@d16k`) | `9b_iq3xxs` `q4kv` (`pp4@d8k` / `tg128@d16k`) | `9b_q4kxl` `q8_0` (`tg128` / `pp8` / `pp16` / `pp64`) | `27b_iq3xxs` `q8_0` (`pp64` / `pp512`) |
|---|---|---|---:|---:|---:|---:|
| `p4_base` | Baseline | Clean Phase 3 `HEAD` (`5604bd7`) | 177.32 / 65.69 | 277.45 / 83.33 | 68.68 / 366.25 / 491.42 / 923.42 | 392.06 / 613.53 |
| `p4a_fa_udot8` | Keep | `GGML_RDNA2_FA_DOT8=1` lossless `udot8` (`11/11` `9b_iq3` won) | 180.05 / 66.04 | 280.71 / 85.10 | - | - |
| `p4a_fa_sdot8` | Reject | `GGML_RDNA2_FA_DOT8=2` `[-119,+119]` `sdot8` (`KLD=0.001653`, `pp3..8` `-4%`) | 180.39 / 66.29 | 270.84 / 84.66 | - | - |
| `p4b_mmvq_dot8_all` | Reject | `MMVQ` `udot8` (`B=8` VGPR `104->114`, `pp8` `-4.82%`) | - | - | 68.56 / 348.59 / 491.23 / 922.10 | 392.89 / 619.86 |
| `p4c_mmq_udot8` | Reject | `MMQ` LDS `udot8` (`J=64` spill first; gated `J=16..32` `pp16..32` `-13..-18%`) | - | - | 67.59 / 365.85 / 405.33 / 918.26 | 392.16 / 617.11 |
| `p4d_mmq_j32_grid` | Keep | `mmq.cu` 80-CU small-grid `J=32` guard (`9b pp64` `+4.18%`, `27b pp64` `+2.32%`) | - | - | 68.74 / 361.99 / 490.70 / 962.03 | 401.16 / 617.09 |

### Gate A — Wave32, Scratch, VGPR & Occupancy Audit (`results/phase4/gate_ab/hip_phase4_kernels.json`)
- Audited **7,909** unique kernels across **143** HSACOs: `non_wave32_count = 0`, total spill/scratch kernels = **1,897** (identical to Phase 3's `1,897`; only unrelated legacy RWKV/Conv/FlashAttn-f16 kernels).

| Kernel Family | P4 Total (Live) | P4 Spills / Scratch | P3 Spills / Scratch |
|---|---:|---:|---:|
| `mul_mat_vec_q` | 323 (323) | 0 | 0 |
| `mul_mat_q` | 1,760 (528) | 0 | 0 |
| `mul_mat_q_few` | 53 (0) | 0 | 0 |
| `flash_attn_tile` / `ext_vec` / `ext_rdna2` | 765 (593) | 0 | 0 |

### Gate B — Correctness, Perplexity & KL Divergence (`results/phase4/gate_ab/`)
| Check | Phase 4 Result | Reference Baseline | Status |
|---|---|---|---|
| `test-backend-ops -o FLASH_ATTN_EXT` | 4466/4466 tests passed (`ROCm0`) | 4466/4466 tests passed | PASS |
| `test-backend-ops -o MUL_MAT` | 2845/2845 tests passed (`ROCm0`) | 2845/2845 tests passed | PASS |
| `test-backend-ops -o MUL_MAT_ID` | 1099/1099 tests passed (`ROCm0`) | 1099/1099 tests passed | PASS |
| `test-backend-ops -o RMS_NORM` | 121/121 tests passed (`ROCm0`) | 121/121 tests passed | PASS |
| `test-backend-ops -o SOFT_MAX` | 241/241 tests passed (`ROCm0`) | 241/241 tests passed | PASS |
| `test-backend-ops -o GATED_DELTA_NET` | 94/94 tests passed (`ROCm0`) | 94/94 tests passed | PASS |
| `test-backend-ops -o SSM_CONV` | 75/75 tests passed (`ROCm0`) | 75/75 tests passed | PASS |
| WikiText-2 6-chunk `9b_q4kxl` (`q8_0`, `-ub 512`) | `PPL = 7.794800`, `Mean KLD = 0.000000 +/- 0.000000`, `99.0% = 0.000039`, `Max = 0.000054`, `Same top p = 100.000 +/- 0.000 %` | `9b_q4kxl_base.logits` (`7.794805`) | PASS |
| WikiText-2 6-chunk `9b_q4kxl` (`q8_0`, `-b 16 -ub 4`) | `PPL = 7.776570`, `Mean KLD = 0.000591 +/- 0.000065`, `99.0% = 0.003704`, `Same top p = 99.085 +/- 0.244 %` | `9b_q4kxl_base.logits` (matches P3) | PASS |
| WikiText-2 6-chunk `9b_q4kxl` (`q4_0`, `-b 16 -ub 4`) | `PPL = 7.835519`, `Mean KLD = -0.000000 +/- 0.000000`, `99.0% = 0.000036`, `Max = 0.000050`, `Same top p = 100.000 +/- 0.000 %` | `p4_base_9b_q4_ub4.logits` (`7.835509`) | PASS |
| WikiText-2 6-chunk `9b_iq3xxs` (`q8_0`, `-ub 512`) | `PPL = 8.0638 +/- 0.52629` | Phase 0 `8.0638 +/- 0.52629` | Exact match |
| WikiText-2 6-chunk `27b_iq3xxs` (`q8_0`, `-ub 512`) | `PPL = 6.7556 +/- 0.43297` | Phase 0 `6.7556 +/- 0.43297` | Exact match |

### `rocprofv3 --kernel-trace` Verification (`results/phase4/rocprof/phase4_rocprof_summary.json`, No `-i pmc`)
| Workload | KV | P4 Active (ms) | P3 Active (ms) | vs P3 Active | K/Pass | `FA RDNA2` / `FA Tile` (ms) | `MMVQ` / `MMQ` (ms) | Scratch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_tg16_d0` | `q8_0` | 12.965 | 12.928 | +0.29% | 779.0 | 0.178 / 0.000 | 11.474 / 0.000 | 0 |
| `9b_tg16_d16k` | `q8_0` | 13.835 | 13.839 | -0.03% | 778.0 | 1.012 / 0.000 | 11.463 / 0.000 | 0 |
| `9b_q4kv_tg16_d16k` | `q4_0` | 13.974 | - | - | 778.0 | 0.686 / 0.000 | 11.874 / 0.000 | 0 |
| `9b_iq3_tg16_d0` | `q8_0` | 9.641 | 9.623 | +0.19% | 779.0 | 0.166 / 0.000 | 8.187 / 0.000 | 0 |
| `9b_iq3_q4kv_tg16_d16k` | `q4_0` | 10.207 | - | - | 778.0 | 0.672 / 0.000 | 8.200 / 0.000 | 0 |
| `27b_tg16_d0` | `q8_0` | 28.368 | 28.070 | +1.06% | 1546.0 | 0.329 / 0.000 | 24.900 / 0.000 | 0 |
| `27b_tg16_d16k` | `q8_0` | 31.215 | 31.098 | +0.38% | 1545.0 | 3.284 / 0.000 | 24.743 / 0.000 | 0 |
| `9b_pp16_d0` | `q8_0` | 31.068 | 31.159 | -0.29% | 1151.0 | 0.000 / 0.250 | 1.911 / 17.858 | 0 |
| `9b_pp64_d0` | `q8_0` | 64.215 | - | - | 1151.0 | 0.000 / 0.312 | 1.922 / 48.896 | 0 |
| `9b_q4kv_pp4_d16k` | `q4_0` | 18.723 | - | - | 938.0 | 1.132 / 0.000 | 14.475 / 0.657 | 0 |
| `9b_iq3_pp16_d0` | `q8_0` | 31.184 | 31.401 | -0.69% | 1151.0 | 0.000 / 0.261 | 1.583 / 18.202 | 0 |
| `27b_pp16_d0` | `q8_0` | 92.381 | 91.739 | +0.70% | 2303.0 | 0.000 / 0.500 | 2.063 / 57.299 | 0 |

- **`q4_0` KV `FA RDNA2` Hardware Proof**: In `9b_q4kv_tg16_d16k`, the 8 `flash_attn_ext_rdna2<256, 1, 4, 4, q4_0, q4_0>` dispatches execute in **0.686 ms** active (`0.672 ms` on `9b_iq3_q4kv_tg16_d16k`), **-32.2%** lower kernel duration than `q8_0` (`1.012 ms`); in `9b_q4kv_pp4_d16k`, `flash_attn_ext_rdna2<256, 4, 4, 4, q4_0, q4_0>` executes all 8 full-attention layers in **1.132 ms**.
- **`9b_pp64_d0` Pillar 4D `J=32` Dispatch Proof**: Of `197` MMQ dispatches per pass in `9b_pp64_d0`, **135** small-grid (`ne01 <= 6144`, `< 80` blocks at `J=64`) tensors (`24x Q8_0`, `46x Q4_K`, `33x Q5_K`, `32x Q6_K`) stepped down to **`J=32`** while **62** large `Gate/Up` tensors (`52x Q4_K`, `10x Q5_K`) stayed at **`J=64`**.
- **`9b_mtp2_server` req2 (`rocprofv3`)**: 29,717 dispatches, **479.44 ms** GPU active (Phase 3: `478.82 ms`, `+0.13%`), `0` scratch events, HIP Graph active (`hipGraphLaunch: 213`).

### Gate C — Full `llama-bench` 72-Row Matrix (`results/phase4/hip/*_bench.jsonl`, `r=3`, `-fa 1`)
> Note on System Environment Shift (`Phase 3` vs `Phase 4`): Between Phase 3 (`01:00`) and Phase 4 (`08:00..09:30`), ambient desktop/compositor baseline VRAM increased by ~`+750..+820 MiB` (`base_vram_mib`: `1059.9 MiB -> 1802..1880 MiB`), introducing a uniform `-1.4%..-2.5%` wall-clock offset on unmodified `q8_0` decode rows already visible on the clean `5604bd7` rebuild (`p4_base` `9b_iq3xxs tg128@d0`: `88.64` vs Phase 3 `90.15`), while `rocprofv3` kernel-active compute times matched Phase 3 (`12.965 vs 12.928 ms`, `31.068 vs 31.159 ms`). Same-session `-r 5` ablations against `p4_base` cleanly isolate the `+0.3%..+2.8%` `FA_DOT8=1` and `+4.18%` `pp64` gains.

| Model | KV | Test | P4 HIP (tok/s) | P3 HIP (tok/s) | vs P3 | P0 HIP (tok/s) | vs P0 | P0 RADV (tok/s) | vs RADV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `q8_0` | `pp512@d0` | 1688.81 +/- 16.83 | 1695.25 | -0.38% | 1634.35 | +3.33% | 1607.73 | 1.050x |
| `9b_q4kxl` | `q8_0` | `tg128@d0` | 68.22 +/- 0.08 | 69.22 | -1.45% | 65.92 | +3.48% | 73.05 | 0.934x |
| `9b_q4kxl` | `q8_0` | `pp2@d8k` | 109.62 +/- 15.41 | 111.56 | -1.74% | 99.71 | +9.94% | 72.17 | 1.519x |
| `9b_q4kxl` | `q8_0` | `pp3@d8k` | 172.10 +/- 10.44 | 175.23 | -1.79% | 154.53 | +11.37% | 109.37 | 1.574x |
| `9b_q4kxl` | `q8_0` | `pp4@d8k` | 221.65 +/- 12.95 | 225.66 | -1.78% | 192.10 | +15.38% | 136.02 | 1.629x |
| `9b_q4kxl` | `q8_0` | `pp8@d8k` | 341.93 +/- 14.69 | 348.17 | -1.79% | 283.26 | +20.71% | 190.47 | 1.795x |
| `9b_q4kxl` | `q8_0` | `tg128@d8k` | 65.95 +/- 0.10 | 66.93 | -1.46% | 64.25 | +2.65% | 69.99 | 0.942x |
| `9b_q4kxl` | `q8_0` | `pp2@d16k` | 114.30 +/- 6.19 | 115.58 | -1.11% | 109.97 | +3.94% | 66.90 | 1.709x |
| `9b_q4kxl` | `q8_0` | `pp3@d16k` | 166.73 +/- 10.17 | 170.95 | -2.47% | 145.08 | +14.92% | 95.49 | 1.746x |
| `9b_q4kxl` | `q8_0` | `pp4@d16k` | 214.77 +/- 10.63 | 219.75 | -2.26% | 181.88 | +18.08% | 117.54 | 1.827x |
| `9b_q4kxl` | `q8_0` | `pp8@d16k` | 325.80 +/- 11.01 | 331.56 | -1.74% | 270.78 | +20.32% | 210.13 | 1.550x |
| `9b_q4kxl` | `q8_0` | `tg128@d16k` | 64.00 +/- 0.07 | 65.07 | -1.64% | 62.37 | +2.61% | 67.87 | 0.943x |
| `9b_q4kxl` | `q4_0` | `pp512@d0` | 1676.46 +/- 17.19 | 1687.60 | -0.66% | 1628.09 | +2.97% | 1591.43 | 1.053x |
| `9b_q4kxl` | `q4_0` | `tg128@d0` | 68.10 +/- 0.04 | 69.39 | -1.86% | 65.87 | +3.39% | 71.14 | 0.957x |
| `9b_q4kxl` | `q4_0` | `pp2@d8k` | 110.86 +/- 15.83 | 112.89 | -1.80% | 98.61 | +12.43% | 79.07 | 1.402x |
| `9b_q4kxl` | `q4_0` | `pp3@d8k` | 174.89 +/- 10.37 | 177.32 | -1.37% | 157.43 | +11.09% | 128.07 | 1.366x |
| `9b_q4kxl` | `q4_0` | `pp4@d8k` | 223.58 +/- 11.86 | 228.22 | -2.03% | 192.71 | +16.02% | 161.56 | 1.384x |
| `9b_q4kxl` | `q4_0` | `pp8@d8k` | 347.84 +/- 11.12 | 353.68 | -1.65% | 284.10 | +22.43% | 232.15 | 1.498x |
| `9b_q4kxl` | `q4_0` | `tg128@d8k` | 66.70 +/- 0.13 | 67.91 | -1.78% | 64.18 | +3.93% | 69.52 | 0.959x |
| `9b_q4kxl` | `q4_0` | `pp2@d16k` | 115.00 +/- 5.57 | 118.36 | -2.84% | 104.21 | +10.35% | 68.18 | 1.687x |
| `9b_q4kxl` | `q4_0` | `pp3@d16k` | 170.06 +/- 8.95 | 174.36 | -2.46% | 146.14 | +16.37% | 101.57 | 1.674x |
| `9b_q4kxl` | `q4_0` | `pp4@d16k` | 218.83 +/- 10.54 | 223.83 | -2.23% | 182.08 | +20.19% | 126.97 | 1.723x |
| `9b_q4kxl` | `q4_0` | `pp8@d16k` | 333.49 +/- 14.42 | 340.18 | -1.97% | 270.75 | +23.17% | 225.53 | 1.479x |
| `9b_q4kxl` | `q4_0` | `tg128@d16k` | 65.31 +/- 0.07 | 66.61 | -1.95% | 62.99 | +3.69% | 67.66 | 0.965x |
| `9b_iq3xxs` | `q8_0` | `pp512@d0` | 2032.24 +/- 26.58 | 2032.88 | -0.03% | 1951.65 | +4.13% | 1431.18 | 1.420x |
| `9b_iq3xxs` | `q8_0` | `tg128@d0` | 88.18 +/- 0.06 | 90.15 | -2.18% | 83.91 | +5.10% | 95.87 | 0.920x |
| `9b_iq3xxs` | `q8_0` | `pp2@d8k` | 131.77 +/- 23.12 | 134.32 | -1.90% | 113.15 | +16.46% | 69.37 | 1.899x |
| `9b_iq3xxs` | `q8_0` | `pp3@d8k` | 207.05 +/- 15.51 | 212.97 | -2.78% | 180.03 | +15.00% | 107.27 | 1.930x |
| `9b_iq3xxs` | `q8_0` | `pp4@d8k` | 265.77 +/- 18.13 | 273.26 | -2.74% | 220.06 | +20.77% | 131.22 | 2.025x |
| `9b_iq3xxs` | `q8_0` | `pp8@d8k` | 434.41 +/- 23.96 | 450.05 | -3.47% | 310.91 | +39.72% | 206.48 | 2.104x |
| `9b_iq3xxs` | `q8_0` | `tg128@d8k` | 84.53 +/- 0.07 | 86.36 | -2.12% | 79.54 | +6.27% | 90.39 | 0.935x |
| `9b_iq3xxs` | `q8_0` | `pp2@d16k` | 134.74 +/- 10.36 | 139.62 | -3.49% | 132.29 | +1.85% | 68.11 | 1.978x |
| `9b_iq3xxs` | `q8_0` | `pp3@d16k` | 201.41 +/- 12.85 | 205.95 | -2.20% | 173.00 | +16.42% | 99.98 | 2.015x |
| `9b_iq3xxs` | `q8_0` | `pp4@d16k` | 255.72 +/- 16.93 | 263.14 | -2.82% | 210.14 | +21.69% | 118.73 | 2.154x |
| `9b_iq3xxs` | `q8_0` | `pp8@d16k` | 414.07 +/- 18.33 | 419.78 | -1.36% | 304.34 | +36.06% | 198.21 | 2.089x |
| `9b_iq3xxs` | `q8_0` | `tg128@d16k` | 81.33 +/- 0.10 | 83.16 | -2.19% | 79.11 | +2.81% | 86.67 | 0.938x |
| `9b_iq3xxs` | `q4_0` | `pp512@d0` | 2019.35 +/- 31.64 | 2029.00 | -0.48% | 1928.34 | +4.72% | 1443.85 | 1.399x |
| `9b_iq3xxs` | `q4_0` | `tg128@d0` | 88.59 +/- 0.05 | 90.53 | -2.14% | 84.15 | +5.27% | 95.45 | 0.928x |
| `9b_iq3xxs` | `q4_0` | `pp2@d8k` | 134.39 +/- 24.04 | 136.89 | -1.83% | 117.05 | +14.82% | 77.04 | 1.744x |
| `9b_iq3xxs` | `q4_0` | `pp3@d8k` | 209.86 +/- 13.11 | 216.90 | -3.24% | 189.42 | +10.79% | 120.36 | 1.744x |
| `9b_iq3xxs` | `q4_0` | `pp4@d8k` | 267.74 +/- 18.54 | 276.78 | -3.27% | 228.64 | +17.10% | 161.48 | 1.658x |
| `9b_iq3xxs` | `q4_0` | `pp8@d8k` | 445.62 +/- 22.21 | 455.70 | -2.21% | 319.67 | +39.40% | 249.80 | 1.784x |
| `9b_iq3xxs` | `q4_0` | `tg128@d8k` | 85.10 +/- 0.55 | 87.80 | -3.07% | 82.29 | +3.41% | 90.71 | 0.938x |
| `9b_iq3xxs` | `q4_0` | `pp2@d16k` | 139.36 +/- 8.74 | 144.20 | -3.36% | 125.36 | +11.17% | 68.87 | 2.024x |
| `9b_iq3xxs` | `q4_0` | `pp3@d16k` | 204.32 +/- 11.91 | 209.98 | -2.69% | 176.05 | +16.06% | 102.47 | 1.994x |
| `9b_iq3xxs` | `q4_0` | `pp4@d16k` | 259.89 +/- 19.39 | 268.72 | -3.28% | 214.79 | +21.00% | 121.79 | 2.134x |
| `9b_iq3xxs` | `q4_0` | `pp8@d16k` | 423.73 +/- 22.93 | 435.28 | -2.65% | 305.74 | +38.59% | 203.27 | 2.085x |
| `9b_iq3xxs` | `q4_0` | `tg128@d16k` | 83.90 +/- 0.05 | 85.92 | -2.35% | 80.51 | +4.21% | 87.14 | 0.963x |
| `27b_iq3xxs` | `q8_0` | `pp512@d0` | 615.52 +/- 3.29 | 616.42 | -0.15% | 585.44 | +5.14% | 423.42 | 1.454x |
| `27b_iq3xxs` | `q8_0` | `tg128@d0` | 32.00 +/- 0.01 | 32.37 | -1.12% | 30.69 | +4.27% | 33.40 | 0.958x |
| `27b_iq3xxs` | `q8_0` | `pp2@d8k` | 51.20 +/- 3.73 | 51.54 | -0.66% | 46.87 | +9.24% | 39.31 | 1.302x |
| `27b_iq3xxs` | `q8_0` | `pp3@d8k` | 77.66 +/- 3.73 | 78.47 | -1.03% | 70.89 | +9.55% | 56.50 | 1.375x |
| `27b_iq3xxs` | `q8_0` | `pp4@d8k` | 98.93 +/- 4.10 | 99.70 | -0.77% | 78.75 | +25.62% | 65.75 | 1.505x |
| `27b_iq3xxs` | `q8_0` | `pp8@d8k` | 155.00 +/- 4.92 | 156.00 | -0.64% | 105.65 | +46.72% | 89.75 | 1.727x |
| `27b_iq3xxs` | `q8_0` | `tg128@d8k` | 30.45 +/- 0.01 | 30.80 | -1.14% | 29.53 | +3.10% | 32.60 | 0.934x |
| `27b_iq3xxs` | `q8_0` | `pp2@d16k` | 50.79 +/- 2.58 | 51.35 | -1.10% | 49.00 | +3.65% | 37.73 | 1.346x |
| `27b_iq3xxs` | `q8_0` | `pp3@d16k` | 73.09 +/- 3.66 | 75.40 | -3.06% | 66.16 | +10.47% | 51.95 | 1.407x |
| `27b_iq3xxs` | `q8_0` | `pp4@d16k` | 94.23 +/- 3.88 | 94.89 | -0.70% | 74.61 | +26.30% | 60.93 | 1.546x |
| `27b_iq3xxs` | `q8_0` | `pp8@d16k` | 144.07 +/- 4.28 | 145.51 | -0.99% | 101.49 | +41.96% | 83.09 | 1.734x |
| `27b_iq3xxs` | `q8_0` | `tg128@d16k` | 29.06 +/- 0.06 | 29.49 | -1.46% | 28.59 | +1.63% | 30.94 | 0.939x |
| `27b_iq3xxs` | `q4_0` | `pp512@d0` | 615.13 +/- 2.07 | 614.82 | +0.05% | 584.11 | +5.31% | 414.02 | 1.486x |
| `27b_iq3xxs` | `q4_0` | `tg128@d0` | 32.03 +/- 0.07 | 32.44 | -1.26% | 30.68 | +4.40% | 32.65 | 0.981x |
| `27b_iq3xxs` | `q4_0` | `pp2@d8k` | 50.72 +/- 4.32 | 53.21 | -4.67% | 46.71 | +8.59% | 39.30 | 1.290x |
| `27b_iq3xxs` | `q4_0` | `pp3@d8k` | 75.58 +/- 4.39 | 78.84 | -4.14% | 71.33 | +5.96% | 56.45 | 1.339x |
| `27b_iq3xxs` | `q4_0` | `pp4@d8k` | 97.08 +/- 4.25 | 101.21 | -4.08% | 79.21 | +22.56% | 65.52 | 1.482x |
| `27b_iq3xxs` | `q4_0` | `pp8@d8k` | 154.64 +/- 3.56 | 160.11 | -3.42% | 105.37 | +46.76% | 76.80 | 2.014x |
| `27b_iq3xxs` | `q4_0` | `tg128@d8k` | 30.80 +/- 0.24 | 31.51 | -2.28% | 29.77 | +3.46% | 31.63 | 0.974x |
| `27b_iq3xxs` | `q4_0` | `pp2@d16k` | 52.37 +/- 2.69 | 53.13 | -1.43% | 45.77 | +14.44% | 37.42 | 1.400x |
| `27b_iq3xxs` | `q4_0` | `pp3@d16k` | 75.20 +/- 3.40 | 76.17 | -1.28% | 67.05 | +12.14% | 53.18 | 1.414x |
| `27b_iq3xxs` | `q4_0` | `pp4@d16k` | 96.85 +/- 4.18 | 97.67 | -0.84% | 75.63 | +28.05% | 63.12 | 1.534x |
| `27b_iq3xxs` | `q4_0` | `pp8@d16k` | 151.27 +/- 4.78 | 152.00 | -0.48% | 101.62 | +48.86% | 85.23 | 1.775x |
| `27b_iq3xxs` | `q4_0` | `tg128@d16k` | 30.29 +/- 0.06 | 30.62 | -1.07% | 29.16 | +3.88% | 31.04 | 0.976x |

#### Supplementary Short-Prompt Comparison (`p=16..64`, `d=0`, `q8_0/q8_0`)
| Model | Test | P4 HIP `-r 3` (tok/s) | P4 `-r 5` (`p4d`) | P3 HIP `-r 3` | P4 vs P3 (`-r 3`) | RADV Vulkan Ref `-r 3` | P4 `-r 3` vs RADV |
|---|---|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `pp16@d0` | 464.72 +/- 48.58 | 490.70 | 480.40 | -3.26% | 276.45 | 1.681x |
| `9b_q4kxl` | `pp24@d0` | 609.59 +/- 15.79 | 616.26 | 617.01 | -1.20% | 403.44 | 1.511x |
| `9b_q4kxl` | `pp32@d0` | 718.62 +/- 15.13 | 727.38 | 730.07 | -1.57% | 563.02 | 1.276x |
| `9b_q4kxl` | `pp64@d0` | 956.88 +/- 16.51 | 962.03 | 920.23 | +3.98% | 952.02 | 1.005x |
| `9b_iq3xxs` | `pp16@d0` | 467.93 +/- 42.01 | 493.06 | 482.78 | -3.08% | 330.26 | 1.417x |
| `9b_iq3xxs` | `pp24@d0` | 646.45 +/- 16.27 | 657.38 | 657.88 | -1.74% | 489.86 | 1.320x |
| `9b_iq3xxs` | `pp32@d0` | 789.88 +/- 17.44 | 800.90 | 802.40 | -1.56% | 696.39 | 1.134x |
| `9b_iq3xxs` | `pp64@d0` | 1145.74 +/- 13.09 | 1151.32 | 1153.31 | -0.66% | 990.69 | 1.157x |
| `27b_iq3xxs` | `pp16@d0` | 166.75 +/- 5.93 | 168.89 | 168.62 | -1.11% | 111.37 | 1.497x |
| `27b_iq3xxs` | `pp24@d0` | 229.66 +/- 1.53 | 231.70 | 232.67 | -1.30% | 163.84 | 1.402x |
| `27b_iq3xxs` | `pp32@d0` | 280.14 +/- 2.49 | 281.99 | 281.82 | -0.60% | 226.06 | 1.239x |
| `27b_iq3xxs` | `pp64@d0` | 400.67 +/- 2.81 | 401.16 | 392.30 | +2.13% | 325.93 | 1.229x |

### Gate D — Full `llama-server` MTP End-to-End Matrix (15 Prompts) & VRAM/GTT Telemetry
| Model / Draft | Case | P4 pp (tok/s) | P4 tg (tok/s) | P3 tg | vs P3 | P0 HIP tg | vs P0 | P0 RADV tg | vs RADV | P4 wall (s) | Accept (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` mtp2 | `short_greedy` | 865.43 | 96.48 | 99.20 | -2.75% | 90.65 | +6.43% | 99.33 | 0.971x | 2.73 | 57.6% |
| `9b_q4kxl` mtp2 | `short_temp07` | 876.87 | 94.23 | 97.83 | -3.68% | 89.62 | +5.14% | 105.99 | 0.889x | 2.79 | 55.8% |
| `9b_q4kxl` mtp2 | `ctx4k_greedy` | 1532.15 | 102.96 | 106.39 | -3.22% | 94.76 | +8.66% | 99.06 | 1.039x | 6.28 | 69.4% |
| `9b_q4kxl` mtp3 | `short_greedy` | 867.38 | 99.90 | 103.01 | -3.02% | 88.49 | +12.89% | 101.87 | 0.981x | 2.63 | 51.5% |
| `9b_q4kxl` mtp3 | `short_temp07` | 873.00 | 92.43 | 95.66 | -3.38% | 82.18 | +12.47% | 102.64 | 0.901x | 2.84 | 45.1% |
| `9b_q4kxl` mtp3 | `ctx4k_greedy` | 1532.65 | 106.21 | 110.16 | -3.59% | 95.18 | +11.59% | 99.58 | 1.067x | 6.22 | 61.5% |
| `9b_iq3xxs` mtp2 | `short_greedy` | 1025.94 | 106.90 | 113.21 | -5.57% | 114.36 | -6.52% | 115.08 | 0.929x | 2.46 | 49.8% |
| `9b_iq3xxs` mtp2 | `short_temp07` | 1051.10 | 106.38 | 112.99 | -5.85% | 110.25 | -3.50% | 112.86 | 0.943x | 2.47 | 49.8% |
| `9b_iq3xxs` mtp2 | `ctx4k_greedy` | 1813.22 | 117.58 | 123.35 | -4.68% | 105.70 | +11.24% | 117.79 | 0.998x | 5.37 | 65.5% |
| `27b_iq3xxs` mtp2 | `short_greedy` | 372.11 | 51.73 | 53.00 | -2.38% | 50.54 | +2.36% | 48.32 | 1.071x | 5.12 | 60.2% |
| `27b_iq3xxs` mtp2 | `short_temp07` | 373.36 | 53.63 | 54.88 | -2.29% | 50.09 | +7.07% | 49.37 | 1.086x | 4.94 | 64.4% |
| `27b_iq3xxs` mtp2 | `ctx4k_greedy` | 567.10 | 52.91 | 54.40 | -2.74% | 48.15 | +9.87% | 50.90 | 1.039x | 15.56 | 68.3% |
| `27b_iq3xxs` mtp3 | `short_greedy` | 371.46 | 50.97 | 52.06 | -2.10% | 44.54 | +14.41% | 47.13 | 1.081x | 5.19 | 47.5% |
| `27b_iq3xxs` mtp3 | `short_temp07` | 373.17 | 56.64 | 57.98 | -2.31% | 43.71 | +29.58% | 44.61 | 1.270x | 4.69 | 56.9% |
| `27b_iq3xxs` mtp3 | `ctx4k_greedy` | 568.86 | 54.91 | 56.28 | -2.42% | 44.25 | +24.10% | 51.89 | 1.058x | 15.39 | 58.5% |

#### Phase 4 VRAM & GTT Residency (`*_vram.json`)
| Run | P4 Base VRAM | P4 Peak VRAM | P4 dVRAM | P4 dGTT | P3 dVRAM | P0 Peak VRAM | P4 Peak vs P0 Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl_mtp2` | 1816.5 | 8223.7 | 6407.2 | 18.1 | 6379.8 | 8922.0 | -698.3 |
| `9b_q4kxl_mtp3` | 1802.0 | 8229.1 | 6427.1 | 20.1 | 6388.3 | 9057.8 | -828.7 |
| `9b_iq3xxs_mtp2` | 1879.7 | 6722.1 | 4842.3 | 28.1 | 4757.2 | 7438.9 | -716.8 |
| `27b_iq3xxs_bench_d8k16k` | 12686.2 | 14502.1 | 1815.9 | 21.8 | 1636.9 | 14979.1 | -477.0 |
| `27b_iq3xxs_mtp2` | 1805.0 | 14746.9 | 12942.0 | 54.1 | 12632.9 | 15277.0 | -530.1 |
| `27b_iq3xxs_mtp3` | 1879.7 | 14481.9 | 12602.2 | 20.1 | 12636.9 | 15482.9 | -1001.0 |


---
## Phase 5 — Qwen3.5 Hybrid `Gated-DeltaNet` / `SSM_CONV` Fusion, `Q8_1` Epilogue Cache & F16 KV FlashAttention
### Architectural Changes Implemented (Branch `gfx1030-optimizations`)
- **`P5-A` (Kept): RDNA2 Thin-Matrix `mmvf` Routing & `GDN-MMA` Guard (`mmvf.cu`, `gated-delta-net-mma.cu`)**:
  - Guarded `gated-delta-net-mma.cu` on RDNA2 (`#if !defined(RDNA2) NO_DEVICE_CODE; #endif`) to eliminate unused WMMA instantiations on `gfx1030`.
  - Added `col_blocks_in_z` `gridDim.z` batch tiling for `ncols_dst > MMVF_MAX_BATCH_SIZE` (`8`) and routed RDNA2 thin F32/F16/BF16 matrices (`GGML_CUDA_CC_IS_RDNA2(cc) && ne11 <= 64 && src0_ne[1] >= 2 && src0_ne[2] * src0_ne[3] <= 128 && src0_ne[1] <= 128 && src0_ne[1] * src0_ne[2] * src0_ne[3] <= 128`) onto `mmvf` instead of falling back to `rocBLAS`, lifting short-prompt `pp16..64` throughput across `9B` and `27B` by `+10.1%..+34.7%` vs Phase 4 while leaving `-ub 512` bit-exact (`Mean KLD = 0.000000`).
- **`P5-B` (Kept): Fused `Gated-DeltaNet` Gate & Beta Projections (`gated_delta_net.{cuh,cu}`, `fusion.cu`)**:
  - Fused the hybrid linear-attention control projection chain (`mm_alpha -> [reshape] -> add(dt_bias) -> unary(softplus) -> mul(ssm_a) -> [reshape] -> mm_beta -> [reshape] -> unary(sigmoid)`) into `fused_gdn_gate_beta_f32` matched by `ggml_cuda_match_gdn_gate_beta` in `fusion.cu`.
  - Pattern matching and allocation dependencies are completely batch-size-independent between `graph_optimize` and `graph_compute`, with runtime dispatch gated to `ggml_nrows(gdn_gb.cur) <= 64` so `-ub 512` prefill preserves `cublasSgemm`.
- **`P5-C` (Kept): Fused `SSM_CONV` + `SiLU` + Split-Head Q/K L2 Norm & Causal Chronological Fix (`ssm-conv.{cuh,cu}`, `fusion.cu`)**:
  - Added `ssm_conv_silu_qkl2_f32<mode, d_conv>` (`mode = 0, 1, 2`) and `ssm_conv_long_token_silu_qkl2_f32` fusing the 1D causal convolution (`d_conv = 4`), optional sliding state scatter (`mode = 1`), `SiLU` gating, and split-head Q/K RMS/L2 normalization into a single launch, paired with `ggml_cuda_match_ssm_conv_qkl2` and a `std::rotate` pre-pass in `ggml_cuda_fusion_add_alloc_deps` to group separated `CONCAT -> VIEW -> VIEW -> CPY` state chains ahead of `SSM_CONV`.
  - Resolved an initial Gate B `q4_0 -ub 4` KLD drift (`Mean KLD = 0.001784`) by restoring strict chronological causal summation order in `ssm-conv.cu` (`hist[0..k1-1] * w[0..k1-1]` accumulated before `x_new * w[k1]`), eliminating float non-associativity drift (`Mean KLD = -0.000000`, `Same top p = 100.000%`).
- **`P5-D` (Kept): Fused `Q8_1` MMVQ Cache Epilogues in `RMSNorm` and Gated Unary Ops (`common.cuh`, `ggml-cuda.cu`, `norm.{cuh,cu}`, `unary.{cuh,cu}`, `fusion.cu`)**:
  - Enabled `GGML_RDNA2_MMVQ_Q8_CACHE=1` globally in `common.cuh` with `q8_1_cache_written_in_step` invalidation tracking (`prepare_q8_1_cache_write`), and fused inline `Q8_1` block quantization into `rms_norm_f32` (8-lane sub-warp DPP) and `unary_gated_op_kernel` (Wave32) via 16-node ahead lookup in `fusion.cu`.
  - Cut standalone `Quantize Q8_1` kernel dispatches by `-75.2%` on decode (`129 -> 32` / `257 -> 64`) and `-73.7%` on `9b_mtp2_server` (`3,688 -> 970`).
- **`P5-E1` (Kept): Single-Column `float4` Wave32 `Gated-DeltaNet` & 80-CU Launch Geometry (`gated_delta_net.cu`)**:
  - Set `cols_per_warp = 1, vec4_col = true` (coalesced 16-byte aligned `float4` state loads/stores for `!KDA && !keep_rs_t && S_v == 128 && warp_size == 32`) with `n_cu = 2 * nsm` (`80` physical CUs on `gfx1030`).
- **`P5-E2` (Kept): Native `GGML_TYPE_F16` KV Support in `flash_attn_ext_rdna2` (`fattn-rdna2.cuh`, `fattn-vec.cuh`, `fattn.cu`)**:
  - Added `GGML_TYPE_F16` K and V paths to `flash_attn_ext_rdna2` using streaming 8-byte `uint2` LDS loads and `v_dot2_f32_f16` (`ggml_cuda_mad` against prescaled `half2` query registers without `Q8_1` quantization), and routed RDNA2 `F16`/`Q8_0`/`Q4_0`/`Q4_1` (`D in {64, 128, 256}`, `Q->ne[1] <= 8`) onto `flash_attn_ext_rdna2`.
  - Eliminated all `68/68` draft-head `flash_attn_tile` (`1/4` token) dispatches on `9b_mtp2_server` and improved direct `-ctk f16 -ctv f16` `llama-bench` (`d=8192`) by `+6.3%..+22.2%` vs baseline.
- **`P5-E3` (Rejected): `GGML_CUDA_GRAPH_CHUNK_SIZE` Tuning (`512` vs `1024` vs `0`)**:
  - `1024` and `0` showed slight regressions on `27b` `d=8k` and `9b_mtp2` (`99.67`/`98.45` vs `100.20 tok/s`, wall `2.63s`/`2.67s` vs `2.62s`); kept default `512`.

### Gate A — Static Kernel Resource Audit (`results/phase5/gate_ab/hip_phase5_kernels.{json,md}`)
- **Binary:** `builds/hip-opt/bin/libggml-hip.so.1.1.1` (`143` bundled code objects, `8,098` unique kernels).
- **Wavefront size != 32:** `0`.
- **Total Scratch/Spill Kernels:** `1,896` (all in unrelated legacy `rwkv_wkv*`, `conv2d/3d_implicit_gemm`, `cumsum_cub`, `flash_attn_ext_f16` kernels; `1` fewer than Phase 4's `1,897`).

| Kernel Family | Unique Kernels | Max VGPR | Scratch > 0 or Spill > 0 (`bad`) |
|---|---:|---:|---:|
| `mul_mat_vec_q` | 323 | 168 | 0 |
| `mul_mat_q<` | 1,760 | 256 | 0 |
| `mul_mat_q_few<` | 45 | 0 | 0 |
| `flash_attn_tile` | 436 | 251 | 0 |
| `flash_attn_ext_vec` | 95 | 253 | 0 |
| `flash_attn_ext_rdna2` | 312 | 214 | 0 |
| `gdn/fused_gdn` | 33 | 111 | 0 |
| `ssm_conv` | 56 | 60 | 0 |
| `mul_mat_vec_f` | 672 | 33 | 0 |
| `rms_norm_f32` | 76 | 45 | 0 |
| `unary_gated_op_kernel` | 28 | 17 | 0 |

### Phase 5 Controlled Progressive Ablations & A/B Checks (`results/phase5/ablation/`)
*(Single isolated ablation session; `llama-bench` `-r 5` with `q8_0/q8_0`, plus single-shot MTP2 server verification)*
| Tag | Change | `9B` `pp16` | `9B` `pp32` | `9B` `pp64` | `9B` `tg128@d0` | `9B` `tg128@d8k` | `27B` `pp16` | `27B` `pp64` | `27B` `tg128@d0` | MTP2 `short` tg / wall | MTP2 `ctx4k` tg / wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p5_base` | Phase 4 `ba316c5` | 491.14 | 728.30 | 961.60 | 69.17 | 67.00 | 170.04 | 401.41 | 32.34 | 99.37 / 2.65s | 106.33 / 6.20s |
| `p5a_mmvf_thin` | `+` RDNA2 thin `mmvf` | 644.58 | 882.33 | 1085.57 | 69.18 | 67.03 | 229.86 | 477.73 | 32.34 | 98.62 / 2.66s | 97.24 / 6.33s |
| `p5b_gdn_gate_beta` | `+` `fused_gdn_gate_beta_f32` | 653.05 | 891.40 | 1093.04 | 70.88 | 68.57 | 231.93 | 480.08 | 33.13 | 100.32 / 2.62s | 98.81 / 6.29s |
| `p5c_ssm_conv_fused` | `+` `ssm_conv_silu_qkl2_f32` | 661.62 | 901.96 | 1084.81 | 71.53 | 69.07 | 233.45 | 473.72 | 32.97 | 99.84 / 2.63s | 110.07 / 6.14s |
| `p5d_q8_1_epilogue` | `+` fused `Q8_1` epilogues | 664.89 | 902.26 | 1083.65 | 72.87 | 70.36 | 235.03 | 478.45 | 33.62 | 100.65 / 2.61s | 111.37 / 6.11s |
| `p5e1_gdn_cols1` | `+` GDN `cols1/vec4/80CU` | 663.32 | 906.14 | 1083.60 | 72.86 | 70.41 | 235.21 | 478.43 | 33.68 | 100.61 / 2.61s | 110.95 / 6.12s |
| `p5e2_fa_f16_rdna2` | `+` RDNA2 `F16` KV FA | 665.39 | 904.59 | 1084.76 | 72.90 | 70.39 | 235.50 | 479.08 | 33.55 | 100.82 / 2.61s | 110.44 / 6.11s |

- **`P5-E2` Direct `-ctk f16 -ctv f16` Verification (`9b_q4kxl`, `d=8192`, `p5e2_f16kv_{base,opt}.jsonl`)**:
  - `pp1@d8k`: `57.45 +/- 8.16 -> 61.09 +/- 8.67` (`+6.34%`)
  - `pp4@d8k`: `204.58 +/- 10.81 -> 242.13 +/- 12.39` (`+18.35%`)
  - `pp8@d8k`: `296.66 +/- 10.96 -> 362.55 +/- 16.47` (`+22.21%`)
  - `tg64@d8k`: `65.23 +/- 0.11 -> 69.65 +/- 0.11` (`+6.78%`)
- **`P5-E3` `GGML_CUDA_GRAPH_CHUNK_SIZE` A/B (`p5e3_graph_chunk_{512,1024,0}_*`, rejected)**:
  - `512` (kept): `9B d0/d8k = 72.61 / 69.67`, `27B d0/d8k = 33.46 / 32.08`, MTP2 `short = 100.20 (2.62s)`, `ctx4k = 109.05 (6.14s)`
  - `1024` (rejected): `9B d0/d8k = 72.94 / 70.78`, `27B d0/d8k = 33.87 / 31.92`, MTP2 `short = 99.67 (2.63s)`, `ctx4k = 108.94 (6.18s)`
  - `0` (rejected): `9B d0/d8k = 72.63 / 70.59`, `27B d0/d8k = 33.48 / 31.95`, MTP2 `short = 98.45 (2.67s)`, `ctx4k = 106.87 (6.22s)`

### Gate B — Correctness (`test-backend-ops` & 6-Chunk WikiText-2 PPL/KLD)
- **`test-backend-ops test -b ROCm0` (`results/phase5/gate_ab/test_backend_ops.log`)**: **7/7 ops 100% PASS**
  - `FLASH_ATTN_EXT`: `4466/4466` passed
  - `MUL_MAT`: `2845/2845` passed
  - `MUL_MAT_ID`: `1099/1099` passed
  - `RMS_NORM`: `121/121` passed
  - `SOFT_MAX`: `241/241` passed
  - `GATED_DELTA_NET`: `94/94` passed
  - `SSM_CONV`: `75/75` passed
- **WikiText-2 6-Chunk PPL & KLD (`results/phase5/gate_ab/*`)**:
  - `9b_q4kxl` `q8_0 -b 512 -ub 512` (`9b_q4kxl_ppl_kld_ub512.log`, vs `9b_q4kxl_base.logits` `7.794805`): `PPL = 7.794800 +/- 0.512946` (`dPPL = -0.000005`), `Mean KLD = 0.000000 +/- 0.000000`, `Maximum KLD = 0.000054`, `99.0% KLD = 0.000039`, `Same top p = 100.000 +/- 0.000 %`.
  - `9b_q4kxl` `q8_0 -b 16 -ub 4` (`9b_q4kxl_ppl_kld_ub4.log`, vs `9b_q4kxl_base.logits`): `PPL = 7.776570 +/- 0.511336` (`dPPL = -0.018235`), `Mean KLD = 0.000591 +/- 0.000065`, `Maximum KLD = 0.088403`, `99.0% KLD = 0.003704`, `Same top p = 99.085 +/- 0.244 %`.
  - `9b_q4kxl` `q4_0 -b 16 -ub 4` (`9b_q4kxl_ppl_kld_q4_ub4.log`, vs `p4_base_9b_q4_ub4.logits`): `PPL = 7.835519 +/- 0.516301` (`dPPL = +0.000010`), `Mean KLD = -0.000000 +/- 0.000000`, `Maximum KLD = 0.000050`, `99.0% KLD = 0.000036`, `Same top p = 100.000 +/- 0.000 %`.
  - `9b_iq3xxs` (`9b_iq3xxs_ppl.log`): `PPL = 8.0638 +/- 0.52629` (identical to Phase 0..4 `8.0638`).
  - `27b_iq3xxs` (`27b_iq3xxs_ppl.log`): `PPL = 6.7556 +/- 0.43297` (identical to Phase 0..4 `6.7556`).

### `rocprofv3` Phase 5 vs Phase 4 Hardware Trace (`results/phase5/rocprof/phase5_rocprof_summary.json`)
| Workload | P5 Kernels/Pass | P4 Kernels/Pass (d%) | P5 Wall (ms) | P4 Wall (d%) | P5 Active (ms) | P4 Active (d%) | P5 Gap (ms) | P4 Gap (d%) | `Quantize Q8_1` | Scratch Alloc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_tg16_d0` | 490 | 779 (-37.1%) | 15.577 | 16.247 (-4.1%) | 13.400 | 12.965 (+3.4%) | 2.177 | 3.282 (-33.7%) | 129 -> 32 | 0 |
| `9b_tg16_d16k` | 489 | 778 (-37.1%) | 16.599 | 17.167 (-3.3%) | 14.290 | 13.835 (+3.3%) | 2.309 | 3.332 (-30.7%) | 129 -> 32 | 0 |
| `9b_iq3_tg16_d0` | 490 | 779 (-37.1%) | 12.154 | 12.867 (-5.5%) | 9.946 | 9.641 (+3.2%) | 2.207 | 3.226 (-31.6%) | 129 -> 32 | 0 |
| `27b_tg16_d0` | 969 | 1546 (-37.3%) | 33.412 | 34.645 (-3.6%) | 29.258 | 28.368 (+3.1%) | 4.154 | 6.277 (-33.8%) | 257 -> 64 | 0 |
| `27b_tg16_d16k` | 968 | 1545 (-37.3%) | 36.685 | 37.551 (-2.3%) | 32.469 | 31.215 (+4.0%) | 4.216 | 6.336 (-33.5%) | 257 -> 64 | 0 |
| `9b_q4kv_tg16_d16k` | 489 | 778 (-37.1%) | 16.067 | 17.407 (-7.7%) | 13.811 | 13.974 (-1.2%) | 2.256 | 3.433 (-34.3%) | 129 -> 32 | 0 |
| `9b_iq3_q4kv_tg16_d16k` | 489 | 778 (-37.1%) | 12.708 | 13.505 (-5.9%) | 10.424 | 10.207 (+2.1%) | 2.284 | 3.298 (-30.7%) | 129 -> 32 | 0 |
| `9b_pp16_d0` | 933 | 1151 (-18.9%) | 255.812 | 450.964 (-43.3%) | 22.921 | 31.068 (-26.2%) | 232.891 | 419.896 (-44.5%) | 200 -> 1 | 0 |
| `9b_pp64_d0` | 981 | 1151 (-14.8%) | 271.848 | 468.502 (-42.0%) | 59.315 | 64.215 (-7.6%) | 212.534 | 404.287 (-47.4%) | 200 -> 1 | 0 |
| `9b_iq3_pp16_d0` | 933 | 1151 (-18.9%) | 281.569 | 496.557 (-43.3%) | 24.205 | 31.184 (-22.4%) | 257.364 | 465.373 (-44.7%) | 200 -> 1 | 0 |
| `27b_pp16_d0` | 1869 | 2303 (-18.8%) | 297.624 | 529.949 (-43.8%) | 68.180 | 92.381 (-26.2%) | 229.445 | 437.568 (-47.6%) | 400 -> 1 | 0 |
| `9b_q4kv_pp4_d16k` | 622 | 938 (-33.7%) | 55.961 | 57.284 (-2.3%) | 18.279 | 18.723 (-2.4%) | 37.682 | 38.561 (-2.3%) | 132 -> 33 | 0 |
| `9b_mtp2_server` (`req2`) | 22,366 | 29,717 (-24.7%) | 633.783 | 695.278 (-8.8%) | 492.535 | 479.438 (+2.7%) | 141.248 | 215.840 (-34.6%) | 3,688 -> 970 | 0 |

- **Hardware Dispatch Proof (`9b_mtp2_server req2` & `9b_tg16_d0`)**:
  - `Scratch_Size == 0` for every dispatch across all 13 traces (`0` scratch trace files emitted).
  - `9b_mtp2_server req2` (`hipGraphLaunch = 213`): AQL dispatch gap dropped `-34.6%` (`215.840 -> 141.248 ms`); `68/68` draft-head `F16` FlashAttention dispatches moved off `flash_attn_tile` (`1`/`4` tokens: `45+23 -> 0`) onto `flash_attn_ext_rdna2<256, {1,3}, 4, 4, (ggml_type)1, ...>` (`45 + 23 = 68`); fused kernels fired for `fused_gdn_gate_beta_f32` (`549 + 24 + 24 = 597`), `ssm_conv_silu_qkl2_f32<2, 4>` (`597`), `rms_norm_f32` (`Q8_1` epilogue = `1,665`), and `unary_gated_op_kernel` (`Q8_1` epilogue `silu = 573`, `sigmoid = 260`).

### Gate C — Full 72-Row `llama-bench` Matrix (`-r 3`) & Short-Prompt Comparison
| Model | KV | Test | P5 HIP `-r 3` (tok/s) | P4 HIP | P5 vs P4 | P0 HIP | P5 vs P0 | RADV Ref | P5 vs RADV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `q8_0` | `pp512@d0` | 1656.87 +/- 8.77 | 1688.81 | -1.89% | 1634.35 | +1.38% | 1607.73 | 1.031x |
| `9b_q4kxl` | `q8_0` | `tg128@d0` | 70.25 +/- 0.32 | 68.22 | +2.99% | 65.92 | +6.57% | 73.05 | 0.962x |
| `9b_q4kxl` | `q8_0` | `pp2@d8k` | 112.50 +/- 15.79 | 109.62 | +2.62% | 99.71 | +12.82% | 72.17 | 1.559x |
| `9b_q4kxl` | `q8_0` | `pp3@d8k` | 176.61 +/- 11.47 | 172.10 | +2.62% | 154.53 | +14.28% | 109.37 | 1.615x |
| `9b_q4kxl` | `q8_0` | `pp4@d8k` | 229.13 +/- 14.67 | 221.65 | +3.37% | 192.10 | +19.28% | 136.02 | 1.684x |
| `9b_q4kxl` | `q8_0` | `pp8@d8k` | 347.39 +/- 12.81 | 341.93 | +1.60% | 283.26 | +22.64% | 190.47 | 1.824x |
| `9b_q4kxl` | `q8_0` | `tg128@d8k` | 67.36 +/- 0.06 | 65.95 | +2.13% | 64.25 | +4.84% | 69.99 | 0.962x |
| `9b_q4kxl` | `q8_0` | `pp2@d16k` | 114.90 +/- 10.98 | 114.30 | +0.52% | 109.97 | +4.48% | 66.90 | 1.717x |
| `9b_q4kxl` | `q8_0` | `pp3@d16k` | 169.95 +/- 9.89 | 166.73 | +1.93% | 145.08 | +17.15% | 95.49 | 1.780x |
| `9b_q4kxl` | `q8_0` | `pp4@d16k` | 221.19 +/- 12.36 | 214.77 | +2.99% | 181.88 | +21.61% | 117.54 | 1.882x |
| `9b_q4kxl` | `q8_0` | `pp8@d16k` | 332.34 +/- 12.16 | 325.80 | +2.01% | 270.78 | +22.74% | 210.13 | 1.582x |
| `9b_q4kxl` | `q8_0` | `tg128@d16k` | 66.56 +/- 0.07 | 64.00 | +4.01% | 62.37 | +6.72% | 67.87 | 0.981x |
| `9b_q4kxl` | `q4_0` | `pp512@d0` | 1646.44 +/- 0.31 | 1676.46 | -1.79% | 1628.09 | +1.13% | 1591.43 | 1.035x |
| `9b_q4kxl` | `q4_0` | `tg128@d0` | 71.15 +/- 0.05 | 68.10 | +4.48% | 65.87 | +8.02% | 71.14 | 1.000x |
| `9b_q4kxl` | `q4_0` | `pp2@d8k` | 119.69 +/- 17.51 | 110.86 | +7.96% | 98.61 | +21.38% | 79.07 | 1.514x |
| `9b_q4kxl` | `q4_0` | `pp3@d8k` | 188.49 +/- 9.79 | 174.89 | +7.78% | 157.43 | +19.73% | 128.07 | 1.472x |
| `9b_q4kxl` | `q4_0` | `pp4@d8k` | 233.97 +/- 10.68 | 223.58 | +4.65% | 192.71 | +21.41% | 161.56 | 1.448x |
| `9b_q4kxl` | `q4_0` | `pp8@d8k` | 354.87 +/- 12.48 | 347.84 | +2.02% | 284.10 | +24.91% | 232.15 | 1.529x |
| `9b_q4kxl` | `q4_0` | `tg128@d8k` | 69.49 +/- 0.10 | 66.70 | +4.19% | 64.18 | +8.28% | 69.52 | 1.000x |
| `9b_q4kxl` | `q4_0` | `pp2@d16k` | 125.15 +/- 8.50 | 115.00 | +8.83% | 104.21 | +20.09% | 68.18 | 1.836x |
| `9b_q4kxl` | `q4_0` | `pp3@d16k` | 184.17 +/- 10.19 | 170.06 | +8.30% | 146.14 | +26.02% | 101.57 | 1.813x |
| `9b_q4kxl` | `q4_0` | `pp4@d16k` | 226.82 +/- 10.91 | 218.83 | +3.65% | 182.08 | +24.58% | 126.97 | 1.786x |
| `9b_q4kxl` | `q4_0` | `pp8@d16k` | 340.85 +/- 12.31 | 333.49 | +2.21% | 270.75 | +25.89% | 225.53 | 1.511x |
| `9b_q4kxl` | `q4_0` | `tg128@d16k` | 68.05 +/- 0.10 | 65.31 | +4.18% | 62.99 | +8.03% | 67.66 | 1.006x |
| `9b_iq3xxs` | `q8_0` | `pp512@d0` | 2004.62 +/- 44.30 | 2032.24 | -1.36% | 1951.65 | +2.71% | 1431.18 | 1.401x |
| `9b_iq3xxs` | `q8_0` | `tg128@d0` | 94.11 +/- 0.07 | 88.18 | +6.73% | 83.91 | +12.17% | 95.87 | 0.982x |
| `9b_iq3xxs` | `q8_0` | `pp2@d8k` | 140.21 +/- 23.54 | 131.77 | +6.41% | 113.15 | +23.92% | 69.37 | 2.021x |
| `9b_iq3xxs` | `q8_0` | `pp3@d8k` | 218.67 +/- 13.62 | 207.05 | +5.61% | 180.03 | +21.46% | 107.27 | 2.038x |
| `9b_iq3xxs` | `q8_0` | `pp4@d8k` | 281.68 +/- 15.97 | 265.77 | +5.99% | 220.06 | +28.00% | 131.22 | 2.147x |
| `9b_iq3xxs` | `q8_0` | `pp8@d8k` | 459.77 +/- 28.39 | 434.41 | +5.84% | 310.91 | +47.88% | 206.48 | 2.227x |
| `9b_iq3xxs` | `q8_0` | `tg128@d8k` | 88.50 +/- 0.19 | 84.53 | +4.70% | 79.54 | +11.26% | 90.39 | 0.979x |
| `9b_iq3xxs` | `q8_0` | `pp2@d16k` | 144.39 +/- 11.26 | 134.74 | +7.16% | 132.29 | +9.15% | 68.11 | 2.120x |
| `9b_iq3xxs` | `q8_0` | `pp3@d16k` | 209.58 +/- 13.32 | 201.41 | +4.06% | 173.00 | +21.14% | 99.98 | 2.096x |
| `9b_iq3xxs` | `q8_0` | `pp4@d16k` | 264.20 +/- 20.48 | 255.72 | +3.32% | 210.14 | +25.73% | 118.73 | 2.225x |
| `9b_iq3xxs` | `q8_0` | `pp8@d16k` | 441.60 +/- 21.82 | 414.07 | +6.65% | 304.34 | +45.10% | 198.21 | 2.228x |
| `9b_iq3xxs` | `q8_0` | `tg128@d16k` | 85.74 +/- 0.21 | 81.33 | +5.42% | 79.11 | +8.38% | 86.67 | 0.989x |
| `9b_iq3xxs` | `q4_0` | `pp512@d0` | 1963.17 +/- 28.91 | 2019.35 | -2.78% | 1928.34 | +1.81% | 1443.85 | 1.360x |
| `9b_iq3xxs` | `q4_0` | `tg128@d0` | 93.01 +/- 0.35 | 88.59 | +4.99% | 84.15 | +10.52% | 95.45 | 0.974x |
| `9b_iq3xxs` | `q4_0` | `pp2@d8k` | 142.04 +/- 24.13 | 134.39 | +5.70% | 117.05 | +21.36% | 77.04 | 1.844x |
| `9b_iq3xxs` | `q4_0` | `pp3@d8k` | 224.75 +/- 17.57 | 209.86 | +7.10% | 189.42 | +18.65% | 120.36 | 1.867x |
| `9b_iq3xxs` | `q4_0` | `pp4@d8k` | 288.86 +/- 19.01 | 267.74 | +7.89% | 228.64 | +26.34% | 161.48 | 1.789x |
| `9b_iq3xxs` | `q4_0` | `pp8@d8k` | 474.62 +/- 35.58 | 445.62 | +6.51% | 319.67 | +48.47% | 249.80 | 1.900x |
| `9b_iq3xxs` | `q4_0` | `tg128@d8k` | 91.42 +/- 0.23 | 85.10 | +7.43% | 82.29 | +11.10% | 90.71 | 1.008x |
| `9b_iq3xxs` | `q4_0` | `pp2@d16k` | 155.22 +/- 13.43 | 139.36 | +11.38% | 125.36 | +23.82% | 68.87 | 2.254x |
| `9b_iq3xxs` | `q4_0` | `pp3@d16k` | 224.87 +/- 16.54 | 204.32 | +10.06% | 176.05 | +27.73% | 102.47 | 2.194x |
| `9b_iq3xxs` | `q4_0` | `pp4@d16k` | 278.10 +/- 20.72 | 259.89 | +7.01% | 214.79 | +29.48% | 121.79 | 2.283x |
| `9b_iq3xxs` | `q4_0` | `pp8@d16k` | 442.56 +/- 23.85 | 423.73 | +4.44% | 305.74 | +44.75% | 203.27 | 2.177x |
| `9b_iq3xxs` | `q4_0` | `tg128@d16k` | 88.77 +/- 0.48 | 83.90 | +5.80% | 80.51 | +10.25% | 87.14 | 1.019x |
| `27b_iq3xxs` | `q8_0` | `pp512@d0` | 604.19 +/- 0.87 | 615.52 | -1.84% | 585.44 | +3.20% | 423.42 | 1.427x |
| `27b_iq3xxs` | `q8_0` | `tg128@d0` | 32.81 +/- 0.02 | 32.00 | +2.51% | 30.69 | +6.89% | 33.40 | 0.982x |
| `27b_iq3xxs` | `q8_0` | `pp2@d8k` | 52.74 +/- 3.92 | 51.20 | +3.00% | 46.87 | +12.52% | 39.31 | 1.342x |
| `27b_iq3xxs` | `q8_0` | `pp3@d8k` | 81.96 +/- 5.51 | 77.66 | +5.53% | 70.89 | +15.61% | 56.50 | 1.451x |
| `27b_iq3xxs` | `q8_0` | `pp4@d8k` | 104.92 +/- 5.00 | 98.93 | +6.06% | 78.75 | +33.23% | 65.75 | 1.596x |
| `27b_iq3xxs` | `q8_0` | `pp8@d8k` | 161.14 +/- 4.92 | 155.00 | +3.96% | 105.65 | +52.53% | 89.75 | 1.795x |
| `27b_iq3xxs` | `q8_0` | `tg128@d8k` | 31.17 +/- 0.03 | 30.45 | +2.37% | 29.53 | +5.55% | 32.60 | 0.956x |
| `27b_iq3xxs` | `q8_0` | `pp2@d16k` | 53.64 +/- 2.66 | 50.79 | +5.62% | 49.00 | +9.48% | 37.73 | 1.422x |
| `27b_iq3xxs` | `q8_0` | `pp3@d16k` | 77.83 +/- 3.71 | 73.09 | +6.48% | 66.16 | +17.63% | 51.95 | 1.498x |
| `27b_iq3xxs` | `q8_0` | `pp4@d16k` | 95.75 +/- 4.66 | 94.23 | +1.61% | 74.61 | +28.34% | 60.93 | 1.571x |
| `27b_iq3xxs` | `q8_0` | `pp8@d16k` | 146.26 +/- 5.03 | 144.07 | +1.52% | 101.49 | +44.11% | 83.09 | 1.760x |
| `27b_iq3xxs` | `q8_0` | `tg128@d16k` | 29.48 +/- 0.37 | 29.06 | +1.45% | 28.59 | +3.10% | 30.94 | 0.953x |
| `27b_iq3xxs` | `q4_0` | `pp512@d0` | 594.37 +/- 11.49 | 615.13 | -3.38% | 584.11 | +1.76% | 414.02 | 1.436x |
| `27b_iq3xxs` | `q4_0` | `tg128@d0` | 32.22 +/- 0.06 | 32.03 | +0.57% | 30.68 | +5.00% | 32.65 | 0.987x |
| `27b_iq3xxs` | `q4_0` | `pp2@d8k` | 52.74 +/- 1.87 | 50.72 | +3.99% | 46.71 | +12.92% | 39.30 | 1.342x |
| `27b_iq3xxs` | `q4_0` | `pp3@d8k` | 74.14 +/- 4.04 | 75.58 | -1.91% | 71.33 | +3.93% | 56.45 | 1.313x |
| `27b_iq3xxs` | `q4_0` | `pp4@d8k` | 100.43 +/- 5.42 | 97.08 | +3.45% | 79.21 | +26.79% | 65.52 | 1.533x |
| `27b_iq3xxs` | `q4_0` | `pp8@d8k` | 154.34 +/- 4.74 | 154.64 | -0.19% | 105.37 | +46.47% | 76.80 | 2.010x |
| `27b_iq3xxs` | `q4_0` | `tg128@d8k` | 31.64 +/- 0.14 | 30.80 | +2.73% | 29.77 | +6.28% | 31.63 | 1.000x |
| `27b_iq3xxs` | `q4_0` | `pp2@d16k` | 53.81 +/- 3.25 | 52.37 | +2.75% | 45.77 | +17.58% | 37.42 | 1.438x |
| `27b_iq3xxs` | `q4_0` | `pp3@d16k` | 77.00 +/- 3.76 | 75.20 | +2.40% | 67.05 | +14.84% | 53.18 | 1.448x |
| `27b_iq3xxs` | `q4_0` | `pp4@d16k` | 97.62 +/- 5.15 | 96.85 | +0.80% | 75.63 | +29.07% | 63.12 | 1.547x |
| `27b_iq3xxs` | `q4_0` | `pp8@d16k` | 152.38 +/- 5.21 | 151.27 | +0.73% | 101.62 | +49.95% | 85.23 | 1.788x |
| `27b_iq3xxs` | `q4_0` | `tg128@d16k` | 30.81 +/- 0.02 | 30.29 | +1.71% | 29.16 | +5.66% | 31.04 | 0.993x |

#### Supplementary Short-Prompt Comparison (`p=16..64`, `d=0`, `q8_0/q8_0`)
| Model | Test | P5 HIP `-r 3` (tok/s) | P4 HIP `-r 3` | P5 vs P4 | RADV Vulkan Ref `-r 3` | P5 vs RADV |
|---|---|---:|---:|---:|---:|---:|
| `9b_q4kxl` | `pp16@d0` | 626.13 +/- 71.33 | 464.72 | +34.73% | 276.45 | 2.265x |
| `9b_q4kxl` | `pp24@d0` | 754.18 +/- 21.63 | 609.59 | +23.72% | 403.44 | 1.869x |
| `9b_q4kxl` | `pp32@d0` | 876.27 +/- 17.10 | 718.62 | +21.94% | 563.02 | 1.556x |
| `9b_q4kxl` | `pp64@d0` | 1053.54 +/- 14.42 | 956.88 | +10.10% | 952.02 | 1.107x |
| `9b_iq3xxs` | `pp16@d0` | 629.68 +/- 70.12 | 467.93 | +34.57% | 330.26 | 1.907x |
| `9b_iq3xxs` | `pp24@d0` | 839.41 +/- 25.01 | 646.45 | +29.85% | 489.86 | 1.714x |
| `9b_iq3xxs` | `pp32@d0` | 992.20 +/- 21.86 | 789.88 | +25.61% | 696.39 | 1.425x |
| `9b_iq3xxs` | `pp64@d0` | 1294.41 +/- 29.44 | 1145.74 | +12.98% | 990.69 | 1.307x |
| `27b_iq3xxs` | `pp16@d0` | 223.99 +/- 9.51 | 166.75 | +34.33% | 111.37 | 2.011x |
| `27b_iq3xxs` | `pp24@d0` | 307.74 +/- 3.33 | 229.66 | +34.00% | 163.84 | 1.878x |
| `27b_iq3xxs` | `pp32@d0` | 362.28 +/- 3.40 | 280.14 | +29.32% | 226.06 | 1.603x |
| `27b_iq3xxs` | `pp64@d0` | 468.91 +/- 7.07 | 400.67 | +17.03% | 325.93 | 1.439x |

### Gate D — Full `llama-server` MTP End-to-End Matrix (15 Prompts) & VRAM/GTT Telemetry
- *Cold vs Warm First-Request `pp` Note*: In Gate D, `short_greedy` is the first un-warmed `70`-token request after server startup and includes cold `rocBLAS` Tensile init plus initial `n_t > 32` vs `<= 32` graph reallocation (`graph reallocs = 2/3 -> 3/5 -> 17/7` in `*_server.log`), yielding `270.56 / 269.98 / 297.22 / 185.28 / 188.63 tok/s`, whereas immediate warm `short_temp07` (`pp=70`) runs `875.09 / 868.81 / 1035.67 / 370.18 / 363.53 tok/s`. All `15/15` decode (`tg`) cells beat Phase 4 (`+0.50%..+5.56%`).

| Model / Draft | Case | P5 pp (tok/s) | P5 tg (tok/s) | P4 tg | vs P4 | P0 HIP tg | vs P0 | P0 RADV tg | vs RADV | P5 wall (s) | Accept (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl` mtp2 | `short_greedy` | 270.56 | 99.84 | 96.48 | +3.48% | 90.65 | +10.14% | 99.33 | 1.005x | 2.81 | 58.5% |
| `9b_q4kxl` mtp2 | `short_temp07` | 875.09 | 97.33 | 94.23 | +3.29% | 89.62 | +8.60% | 105.99 | 0.918x | 2.70 | 55.8% |
| `9b_q4kxl` mtp2 | `ctx4k_greedy` | 1499.95 | 105.24 | 102.96 | +2.22% | 94.76 | +11.07% | 99.06 | 1.062x | 6.34 | 70.9% |
| `9b_q4kxl` mtp3 | `short_greedy` | 269.98 | 101.70 | 99.90 | +1.80% | 88.49 | +14.92% | 101.87 | 0.998x | 2.77 | 51.5% |
| `9b_q4kxl` mtp3 | `short_temp07` | 868.81 | 94.28 | 92.43 | +2.01% | 82.18 | +14.73% | 102.64 | 0.919x | 2.79 | 45.1% |
| `9b_q4kxl` mtp3 | `ctx4k_greedy` | 1497.48 | 108.31 | 106.21 | +1.98% | 95.18 | +13.80% | 99.58 | 1.088x | 6.29 | 61.5% |
| `9b_iq3xxs` mtp2 | `short_greedy` | 297.22 | 112.57 | 106.90 | +5.30% | 114.36 | -1.57% | 115.08 | 0.978x | 2.50 | 49.8% |
| `9b_iq3xxs` mtp2 | `short_temp07` | 1035.67 | 112.30 | 106.38 | +5.56% | 110.25 | +1.86% | 112.86 | 0.995x | 2.34 | 49.8% |
| `9b_iq3xxs` mtp2 | `ctx4k_greedy` | 1778.94 | 123.66 | 117.58 | +5.18% | 105.70 | +16.99% | 117.79 | 1.050x | 5.36 | 66.9% |
| `27b_iq3xxs` mtp2 | `short_greedy` | 185.28 | 52.67 | 51.73 | +1.81% | 50.54 | +4.21% | 48.32 | 1.090x | 5.22 | 61.1% |
| `27b_iq3xxs` mtp2 | `short_temp07` | 370.18 | 54.33 | 53.63 | +1.31% | 50.09 | +8.47% | 49.37 | 1.100x | 4.88 | 64.4% |
| `27b_iq3xxs` mtp2 | `ctx4k_greedy` | 553.69 | 53.67 | 52.91 | +1.44% | 48.15 | +11.46% | 50.90 | 1.054x | 15.80 | 68.3% |
| `27b_iq3xxs` mtp3 | `short_greedy` | 188.63 | 51.52 | 50.97 | +1.09% | 44.54 | +15.66% | 47.13 | 1.093x | 5.32 | 47.5% |
| `27b_iq3xxs` mtp3 | `short_temp07` | 363.53 | 56.92 | 56.64 | +0.50% | 43.71 | +30.23% | 44.61 | 1.276x | 4.67 | 56.0% |
| `27b_iq3xxs` mtp3 | `ctx4k_greedy` | 556.41 | 55.56 | 54.91 | +1.18% | 44.25 | +25.57% | 51.89 | 1.071x | 15.62 | 58.5% |

#### Phase 5 VRAM & GTT Residency (`*_vram.json`)
*(Ambient desktop compositor baseline VRAM was higher during Phase 5 Gate D at `~2076..2229 MiB` vs `~1802..1880 MiB` in Phase 4 and `~1060 MiB` in Phase 3; net `dVRAM` remained essentially flat at `6292..6417 MiB` on 9B Q4_K_XL and `12638..12644 MiB` on 27B IQ3_XXS.)*
| Run | P5 Base VRAM | P5 Peak VRAM | P5 dVRAM | P5 dGTT | P4 Peak VRAM | P4 dVRAM | P0 Peak VRAM | P5 Peak vs P0 Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b_q4kxl_mtp2` | 2196.2 | 8612.8 | 6416.7 | 18.1 | 8223.7 | 6407.2 | 8922.0 | -309.2 |
| `9b_q4kxl_mtp3` | 2228.7 | 8520.3 | 6291.6 | 16.1 | 8229.1 | 6427.1 | 9057.8 | -537.5 |
| `9b_iq3xxs_mtp2` | 2189.7 | 6936.8 | 4747.1 | 30.1 | 6722.1 | 4842.3 | 7438.9 | -502.1 |
| `27b_iq3xxs_bench_d8k16k` | 13016.1 | 14893.9 | 1877.7 | 42.1 | 14502.1 | 1815.9 | 14979.1 | -85.2 |
| `27b_iq3xxs_mtp2` | 2076.4 | 14720.8 | 12644.4 | 24.1 | 14746.9 | 12942.0 | 15277.0 | -556.2 |
| `27b_iq3xxs_mtp3` | 2092.5 | 14730.6 | 12638.1 | 20.1 | 14481.9 | 12602.2 | 15482.9 | -752.3 |
