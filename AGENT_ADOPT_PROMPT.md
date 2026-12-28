# Invariable Agent Adoption Prompt

Copy and paste the prompt inside the code block below into your coding agent (along with the local path to this `llama-cpp-navi21-optimizations` repository if not already open in the workspace).

The prompt is designed to stay safe on live systems: it discovers your current deployment read-only, builds and tests inside an isolated git worktree, enforces **read-only and fail-closed benchmarking by default** (refusing to run or evict loaded models without explicit approval), measures isolated `llama-bench` speedups separately from `llama-server` request latency, and **stops to ask for your explicit approval** before touching any live binary or service configuration.

```text
Adopt the AMD RDNA 2 (gfx1030 / Navi 21) llama.cpp ggml-cuda ROCm/HIP optimization patches from this repository against my current local llama.cpp deployment using an isolated git worktree, verify correctness and A/B uplift on an appropriate local model, and confirm with me before cutting over any live binary or service config.

Follow these 5 phases strictly in order:

## Phase 1: Read-Only Discovery (Do Not Modify Live Files)
1. Verify my AMD GPU topology read-only (e.g. `amd-smi list`, `rocminfo | grep -E 'Name:|gfx'`, and `/sys/class/drm/card*/device/{vendor,mem_info_vram_used}`):
   - Confirm at least one RDNA 2 GPU is present: `gfx1030` (Navi 21: RX 6800/6800 XT/6900 XT/6950 XT, Radeon PRO W6800/V620) is primary; `gfx1031` (RX 6700 XT) and `gfx1032` (RX 6600 XT) share RDNA2 Wave32/`v_dot4`/`v_dot8` ISA under their respective `GPU_TARGETS`. Note that `gfx1010` (RDNA 1) lacks `v_dot4`/`v_dot8` — stop and warn me if no RDNA 2 (`gfx103x`) GPU is present.
2. Locate my active `llama.cpp` deployment and build configuration:
   - Check running processes / routers / systemd units / container mounts / symlinks for `llama-server` or `llama-cli` (for example `llama-swap`, `systemd --user`, `systemctl`, `which llama-server`).
   - Record the active binary path, its `llama-server --version` / git commit, its CMake build cache (`CMakeCache.txt` if present so we preserve `GGML_HIP`, `GGML_HIP_NO_VMM`, `GGML_HIP_GRAPHS`, `GGML_VULKAN`, `GGML_CPU_REPACK`, `GGML_NATIVE`, `GPU_TARGETS`), the underlying `llama.cpp` source checkout path, and which GPU device indices/backends are active.
3. Read only the canonical context in this `navi21-optimizations` repository (avoid glob-reading `patches/*.patch`, which doubles tokens via `combined-*.patch`, and avoid legacy gitignored `ee46715` phase scripts under `scripts/`):
   - `AGENTS.md` (canonical invariants and active vs archived paths)
   - `README.md` (current `b13665` summary and build flags)
   - `docs/TECHNICAL_DOSSIER.md` (top canonical `b13665` section; Phases 0–5 `ee46715` are historical archive)
   - Patch subjects only via `head -n 20 patches/00*.patch` (read full diffs only for conflicting patches; never read `patches/combined-*.patch` alongside `00*.patch`)
   - Tracked scripts only on demand: `scripts/audit_hip_resources.py`, `scripts/bench_ab.sh`, `scripts/parse_results.py`

## Phase 2: Clean Isolated Worktree & Patch Stack Application
1. Create a clean, isolated git worktree from my `llama.cpp` repository branched at my live deployed commit (or `HEAD` if uncommitted/untagged — warn me if the checkout has local modifications):
   - Do not modify my main checkout or live binaries.
2. Prepare a clean baseline reference binary matching my live build flags (either reuse my existing untouched deployed binary via a read-only symlink/wrapper or build a matched baseline worktree build if none is cleanly callable for `llama-bench` / `test-backend-ops` / `llama-perplexity`).
3. Apply `patches/0001-*.patch` through `patches/0008-*.patch` in numeric order (`git am -3`) inside the new isolated worktree:
   - If my `llama.cpp` commit matches `868803eb5` (`b13665`), all 8 patches should apply cleanly.
   - If upstream `ggml/src/ggml-cuda/` has drifted and `git am` reports conflicts, resolve minimally while strictly preserving these tested `gfx1030` invariants:
     - Keep all changes strictly under `ggml/src/ggml-cuda/` and gated to `RDNA2` / `GGML_CUDA_CC_IS_RDNA2(cc)` so RDNA 3/4, NVIDIA CUDA, Vulkan, and CPU paths remain completely untouched.
     - Keep `#if defined(GGML_USE_HIP) __builtin_trap();` stub guards (replacing `NO_DEVICE_CODE;` stubs) so `abort()` hostcall scratch cannot creep into `fattn-tile`, `fattn-vec`, `mmq`, `mmq-few`, or `gated-delta-net-mma`.
     - Preserve upstream `b13665` `MMVQ_PARAMETERS_RDNA2` `nwarps=1, rpb=1` for `B=1` K-quants (`Q4_K`/`Q5_K`/`Q6_K`) and `nwarps=1, rpb=2` for `B=2..8`; keep `nwarps=2/4, rpb=2` for `B=1` simple/non-K types (`Q4_0..Q5_1`, `Q8_0`, `MXFP4`, `NVFP4`).
     - Keep `GGML_RDNA2_IQ_LDS_MIN_NCOLS = 2`, `GGML_RDNA2_MMVQ_HOIST = 0`, `flash_attn_ext_rdna2` gated to `K->ne[1] >= 512 && Q->ne[1] <= 2`, and `gated_delta_net` `vec4_col` gated to `n_tokens <= 4 || H * n_seqs * (S_v / 16) < 2 * nsm`.
     - Keep `v_dot8_u32_u4` strictly in `flash_attn_ext_rdna2` (do not add `udot8`/`sdot8` to `MMVQ` or `MMQ` where per-block `sw` compensation hurts performance/spills, and do not enable non-temporal/`slc` weight loads that bypass `MALL`).

## Phase 3: Isolated Build, Gate A Audit & Unit Tests
1. Build in a clean Release build directory inside the worktree using my live CMake flags plus:
   `-DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON -DGGML_CUDA_COMPRESSION_MODE=size`
   (If `ccache` is installed, pass `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache`; keep `-Rpass-analysis=kernel-resource-usage` opt-in via `VERBOSE_REG_ANALYSIS=1`. Adjust `gfx1030` only if targeting `gfx1031`/`gfx1032`, and keep `GGML_CUDA_FA_QUANTS="q4_0-q4_0;q4_1-q4_1;q8_0-q8_0;f16-f16;bf16-bf16"` or `GGML_CUDA_FA_ALL_QUANTS=ON`).
2. Run `scripts/audit_hip_resources.py <path/to/libggml-hip.so> --out-json gate_a.json --out-md gate_a.md --arch gfx1030` and verify:
   - `non_wave32_count = 0`
   - `0` scratch bytes and `0` VGPR/SGPR spills across all active kernel families (`mul_mat_vec_q`, `mul_mat_q`, `mul_mat_q_few`, `flash_attn_tile`, `flash_attn_ext_vec`, `flash_attn_ext_rdna2`, `gated_delta_net`/`fused_gdn`, `ssm_conv`, `mul_mat_vec_f`, `rms_norm_f32`, `unary_gated_op_kernel`).
3. Verify the AMD GPU is idle (`amd-smi` shows no active compute jobs, VRAM below limit, junction `< 85 C`). **Hard rule:** If models are currently loaded or serving on the GPU, STOP and ask for my explicit permission before unloading, evicting, or restarting any workload. Then run:
   `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES="" <build_dir>/bin/test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT,MUL_MAT,MUL_MAT_ID,RMS_NORM,SOFT_MAX,GATED_DELTA_NET,SSM_CONV`
   (and verify Vulkan/CPU backends if co-compiled). Note: Never pass `-i pmc` or `--pmc` to `rocprofv3` on `gfx1030`.

## Phase 4: Model Selection & Measured A/B Uplift + Parity Testing
1. Identify the best local GGUF model(s) configured for my RDNA 2 GPU (preferring hybrid/dense models with `Q4_K`/`IQ3_XXS` weights, `q8_0` or `q4_0` KV cache, and native `draft-mtp` if supported). Ask me briefly if multiple equal candidates exist.
2. Ensure benchmarking stays read-only and fail-closed before each pass:
   - With `scripts/bench_ab.sh`, passing `LLAMA_SWAP_URL=http://127.0.0.1:<port>` runs a read-only `GET /running` check and aborts if models are active (`ALLOW_SWAP_UNLOAD=0`). **Never** set `ALLOW_SWAP_UNLOAD=1` or stop active services unless I explicitly confirm eviction.
   - Run matched Baseline vs Patched passes (`scripts/bench_ab.sh hip ...` and optionally `scripts/bench_ab.sh vulkan ...`, summarized via `scripts/parse_results.py`) plus a teacher-forced `llama-perplexity` check (`>= 6` chunks, `-fa on`, `-ctk q8_0 -ctv q8_0` and `-ub 4 -ctk q4_0 -ctv q4_0` KLD if comparing logits).
3. Present a clear report containing:
   - Hardware, base vs patched commit, CMake flags, and Gate A spill audit result
   - `test-backend-ops` (`7/7`), `llama-perplexity` / KLD parity, and whether greedy `llama-server` outputs matched (`exact` vs `DIFF!`)
   - Complete A/B uplift table explicitly separating isolated `llama-bench` speedups from `llama-server` post-prefill `tg tok/s`, full-request `wall_s` speedup, cold first-request vs warm prompt speed, and any outliers
   - Thermals and VRAM delta observed

## Phase 5: Explicit Approval & Reversible Live Cutover
1. **STOP and ask for my explicit confirmation** before overwriting or changing any live binary, symlink, service file, or router configuration.
2. Once I approve, stage the verified build side-by-side in a new versioned directory (preserving my untouched baseline binary AND backing up my router/service config with a documented 1-line rollback command), cut over cleanly, smoke-test live inference on the deployed service (and non-HIP routes if mixed), unload cleanly, and report the final live status and rollback instructions.
```
