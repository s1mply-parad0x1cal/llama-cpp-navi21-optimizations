# AGENTS.md — `llama-cpp-navi21-optimizations`

AMD RDNA 2 (`gfx1030` / Navi 21) `ggml-cuda` (ROCm/HIP) optimization patch stack for `llama.cpp`.

## Canonical Pin & Patch Stack
- **Base commit:** `llama.cpp` `b13665` (`868803eb5`) -> `8e0a273e3` (`8` commits, `18` files under `ggml/src/ggml-cuda/`, `+2,143 / -324`)
- **Apply ONE method only (never both):**
  - Series: `git am -3 patches/00*.patch` (`0001..0008`)
  - Combined: `git apply patches/combined-gfx1030-868803e-to-8e0a273.patch`
- **CMake flag:** `-DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON -DGGML_CUDA_COMPRESSION_MODE=size` (do NOT use deprecated `GGML_ROCM_NO_VMM`).
- **Superseded `ee46715` patches dropped:** `0010..0012` (GDN/SSM_CONV fusion, inline `Q8_1` epilogues) and `J=64->32` MMQ override are upstreamed or dropped in `b13665`.

## Active vs. Archived / Ignored Paths
- **Active tracked:** `README.md`, `AGENT_ADOPT_PROMPT.md`, `docs/TECHNICAL_DOSSIER.md` (Section 0), `benchmarks/b13665_rebase_868803eb.md`, `patches/0001..0008-*.patch`, `scripts/{audit_hip_resources.py,bench_ab.sh,parse_results.py}`
- **Historical archive (tracked, `ee46715` only):** `benchmarks/RESULTS_LEDGER.md`, `benchmarks/phase5_comparison.md`, `docs/TECHNICAL_DOSSIER.md` (Sections 1–4)
- **Untracked / local-only (ignore for adoption):** `builds/`, `build-*/`, `worktrees/`, `results/`, `gfx1030-optimizations/` (stale `ee46715`), root `RESULTS_LEDGER.md`, root `baseline-discovery.md` (contains rejected `slc` MALL-bypass proposal), legacy `scripts/ablate_phase*.sh` / `run_phase*_rocprof.sh` / `bench_phase.sh` / `summarize_phase0.py`

## Non-Negotiable Invariants (Do Not Regress)
1. Gate all changes strictly under `ggml/src/ggml-cuda/` with `defined(RDNA2)` / `GGML_CUDA_CC_IS_RDNA2(cc)`.
2. Wrap dead HIP `NO_DEVICE_CODE;` stubs in `#if defined(GGML_USE_HIP) __builtin_trap();` to keep `abort()` hostcall scratch at `0`.
3. Keep `MMVQ_PARAMETERS_RDNA2` `B=1` K-quants at `nwarps=1, rpb=1` and `B=2..8` at `nwarps=1, rpb=2`; `B=1` simple types at `nwarps=2/4, rpb=2`.
4. Keep `GGML_RDNA2_IQ_LDS_MIN_NCOLS=2`, `GGML_RDNA2_MMVQ_HOIST=0`, `flash_attn_ext_rdna2` gated to `K->ne[1] >= 512 && Q->ne[1] <= 2`, and `gated_delta_net` `vec4_col` gated to `n_tokens <= 4 || H * n_seqs * (S_v / 16) < 2 * nsm`.
5. **Negative ablations (do NOT re-introduce):** no `__builtin_nontemporal_load` (`slc=1`) on weights (`-10%..-22%` `tg128`), no `MMVQ` `Gate+Up` fusion above `B=1` (`-30%..-37%` `pp8`), no `sdot8` or K-loop `udot8` in `MMVQ`/`MMQ`, keep chronological `ssm_conv` causal order, keep `GGML_CUDA_GRAPH_CHUNK_SIZE=512`.

## Safe Fast-Path Commands
- Patch subjects (no duplicate ingest): `head -n 20 patches/00*.patch`
- Gate A spill audit (`0` non-Wave32, `0` spills):
  `scripts/audit_hip_resources.py <build>/bin/libggml-hip.so --out-json gate_a.json --out-md gate_a.md --arch gfx1030`
- Targeted backend ops (valid `-o` names; GPU idle first):
  `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES="" <build>/bin/test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT,MUL_MAT,MUL_MAT_ID,RMS_NORM,SOFT_MAX,GATED_DELTA_NET,SSM_CONV`
- A/B bench (fail-closed when `LLAMA_SWAP_URL` is set; never pass `ALLOW_SWAP_UNLOAD=1` without approval):
  `LLAMA_SWAP_URL=http://127.0.0.1:18080 scripts/bench_ab.sh hip <build> <tag> <model.gguf> quick && scripts/parse_results.py <base_tag> <new_tag>`
- Never pass `-i pmc` or `--pmc` to `rocprofv3` on `gfx1030`.
