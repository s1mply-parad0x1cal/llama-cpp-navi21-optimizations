#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 3 ]; then
    echo "Usage: $0 <hip|vulkan> <build_dir> <tag> [model_keys_or_paths_space_sep] [mode: full|quick]" >&2
    exit 1
fi

BACKEND="$1"
BUILD_DIR="$(realpath "$2")"
TAG="$3"
MODEL_FILTER="${4:-9b_q4kxl 9b_iq3xxs 27b_iq3xxs}"
MODE="${5:-full}"

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/results/$TAG}"
mkdir -p "$OUT_DIR"

HIP_DEV="${HIP_DEV:-0}"
VK_DEV="${VK_DEV:-0}"
THREADS="${THREADS:-8}"
PORT="${PORT:-18299}"
REPS="${REPS:-3}"
MODEL_DIR="${MODEL_DIR:-$HOME/ai_models}"
MAX_IDLE_VRAM_MIB="${MAX_IDLE_VRAM_MIB:-3584}"
MAX_JUNCTION_C="${MAX_JUNCTION_C:-85}"
LLAMA_SWAP_URL="${LLAMA_SWAP_URL:-}"
ALLOW_SWAP_UNLOAD="${ALLOW_SWAP_UNLOAD:-0}"
RUN_MTP="${RUN_MTP:-auto}"
SERVER_WARMUP="${SERVER_WARMUP:-0}"
case "$SERVER_WARMUP" in
    0|1) ;;
    *) echo "ERROR: SERVER_WARMUP must be 0 or 1." >&2; exit 1 ;;
esac

detect_amd_drm_card() {
    local dev
    for dev in /sys/class/drm/card*/device; do
        [ -r "$dev/vendor" ] || continue
        if [ "$(cat "$dev/vendor" 2>/dev/null || true)" = "0x1002" ] && [ -r "$dev/mem_info_vram_used" ]; then
            echo "$dev"
            return 0
        fi
    done
    return 0
}

DRM_CARD="${DRM_CARD:-$(detect_amd_drm_card)}"

case "$BACKEND" in
    hip)    DEVICE_NAME="${DEVICE_NAME:-ROCm${HIP_DEV}}" ;;
    vulkan) DEVICE_NAME="${DEVICE_NAME:-Vulkan${VK_DEV}}" ;;
    *)
        echo "ERROR: Unknown backend '$BACKEND' (expected hip|vulkan)" >&2
        exit 1
        ;;
esac

run_isolated() {
    case "$BACKEND" in
        hip)
            env HIP_VISIBLE_DEVICES="$HIP_DEV" ROCR_VISIBLE_DEVICES="$HIP_DEV" CUDA_VISIBLE_DEVICES="" "$@"
            ;;
        vulkan)
            env -u VK_ICD_FILENAMES \
                VK_DRIVER_FILES="${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/radeon_icd.json}" \
                VK_LOADER_LAYERS_DISABLE="${VK_LOADER_LAYERS_DISABLE:-~implicit~}" \
                GGML_VK_VISIBLE_DEVICES="$VK_DEV" \
                CUDA_VISIBLE_DEVICES="" "$@"
            ;;
    esac
}

ensure_gpu_idle() {
    case "$ALLOW_SWAP_UNLOAD" in
        0|false|no|1|true|yes) ;;
        *)
            echo "ERROR: Invalid ALLOW_SWAP_UNLOAD='$ALLOW_SWAP_UNLOAD' (expected 0|false|no|1|true|yes)" >&2
            exit 1
            ;;
    esac

    if [ -n "$LLAMA_SWAP_URL" ]; then
        local base_url="${LLAMA_SWAP_URL%/}"
        local running running_compact
        if ! running=$(curl -sf --max-time 5 "${base_url}/running") || [ -z "$running" ]; then
            echo "ERROR: Failed to query ${base_url}/running (fail-closed router idle check)." >&2
            exit 1
        fi
        running_compact=$(printf '%s' "$running" | tr -d ' \t\r\n')
        if [ "$running_compact" != '{"running":[]}' ]; then
            case "$ALLOW_SWAP_UNLOAD" in
                1|true|yes)
                    echo "Unloading active router model(s) at ${base_url} (ALLOW_SWAP_UNLOAD=1)..."
                    if ! curl -sf --max-time 10 -X POST "${base_url}/api/models/unload" >/dev/null 2>&1; then
                        if ! curl -sf --max-time 10 -X POST "${base_url}/unload" >/dev/null 2>&1; then
                            echo "ERROR: Router unload request failed at ${base_url}." >&2
                            exit 1
                        fi
                    fi
                    sleep 2
                    if ! running=$(curl -sf --max-time 5 "${base_url}/running") || [ -z "$running" ]; then
                        echo "ERROR: Failed to verify ${base_url}/running after unload." >&2
                        exit 1
                    fi
                    running_compact=$(printf '%s' "$running" | tr -d ' \t\r\n')
                    if [ "$running_compact" != '{"running":[]}' ]; then
                        echo "ERROR: Router at ${base_url} still reports active model(s): ${running}" >&2
                        exit 1
                    fi
                    ;;
                *)
                    echo "ERROR: Router at ${base_url} reports active model(s): ${running}. Benchmarking is read-only by default; unload manually or set ALLOW_SWAP_UNLOAD=1 to allow eviction." >&2
                    exit 1
                    ;;
            esac
        fi
    fi

    if command -v amd-smi >/dev/null 2>&1; then
        local kfd_procs
        kfd_procs=$(amd-smi process --gpu "$HIP_DEV" 2>/dev/null || true)
        if printf '%s\n' "$kfd_procs" | grep -qiE '^\s*\|?\s*[0-9]+\s+' && ! printf '%s\n' "$kfd_procs" | grep -qi 'No running processes'; then
            echo "ERROR: Active ROCm/KFD compute process detected on GPU ${HIP_DEV}:" >&2
            printf '%s\n' "$kfd_procs" >&2
            exit 1
        fi
    fi

    if [ -n "$DRM_CARD" ] && [ -r "${DRM_CARD}/mem_info_vram_used" ]; then
        local vram_used vram_mib junction_mc junction_c tf
        vram_used=$(cat "${DRM_CARD}/mem_info_vram_used")
        vram_mib=$(( vram_used / 1048576 ))
        if [ "$vram_mib" -ge "$MAX_IDLE_VRAM_MIB" ]; then
            echo "ERROR: AMD GPU VRAM is ${vram_mib} MiB (>= ${MAX_IDLE_VRAM_MIB} MiB limit) before benchmark!" >&2
            exit 1
        fi
        junction_mc=0
        for tf in "${DRM_CARD}"/hwmon/hwmon*/temp*_label; do
            if [ -f "$tf" ] && grep -q '^junction$' "$tf"; then
                junction_mc=$(cat "${tf%_label}_input")
                break
            fi
        done
        junction_c=$(( junction_mc / 1000 ))
        if [ "$junction_c" -ge "$MAX_JUNCTION_C" ]; then
            echo "ERROR: AMD GPU junction temperature ${junction_c}C >= ${MAX_JUNCTION_C}C stop threshold!" >&2
            exit 1
        fi
        echo "AMD GPU (${DRM_CARD}) idle verified: ${vram_mib} MiB VRAM used, ${junction_c} C junction"
    fi
}

get_model_path() {
    local spec="$1"
    case "$spec" in
        9b_q4kxl)   echo "$MODEL_DIR/Qwen3.5-9B-MTP-UD-Q4_K_XL.gguf" ;;
        9b_iq3xxs)  echo "$MODEL_DIR/Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf" ;;
        27b_iq3xxs) echo "$MODEL_DIR/Qwen3.5-27B-MTP-UD-IQ3_XXS.gguf" ;;
        *)
            if [ -f "$spec" ]; then
                realpath "$spec"
            elif [ -f "$MODEL_DIR/$spec" ]; then
                realpath "$MODEL_DIR/$spec"
            else
                echo "ERROR: Unknown model key or missing file: $spec (searched cwd and MODEL_DIR=$MODEL_DIR)" >&2
                exit 1
            fi
            ;;
    esac
}

get_model_slug() {
    local spec="$1"
    case "$spec" in
        9b_q4kxl|9b_iq3xxs|27b_iq3xxs) echo "$spec" ;;
        *)
            local base
            base="$(basename "$spec")"
            base="${base%.gguf}"
            echo "$base" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9._-]/_/g'
            ;;
    esac
}

should_run_mtp() {
    local model_path="$1"
    case "$RUN_MTP" in
        1|true|yes) return 0 ;;
        0|false|no) return 1 ;;
        auto)
            case "$(basename "$model_path")" in
                *[Mm][Tt][Pp]*) return 0 ;;
                *) return 1 ;;
            esac
            ;;
        *)
            echo "ERROR: Invalid RUN_MTP='$RUN_MTP' (expected auto|0|1)" >&2
            exit 1
            ;;
    esac
}

MON_PID=""
start_vram_sampler() {
    local out_file="$1"
    if [ -z "$DRM_CARD" ] || [ ! -r "${DRM_CARD}/mem_info_vram_used" ]; then
        MON_PID=""
        return 0
    fi
    python3 - "$DRM_CARD" "$out_file" </dev/null >/dev/null 2>&1 <<'PY' &
import json, signal, sys, time
card = sys.argv[1]
out = sys.argv[2]
stop = False
def handler(sig, frame):
    global stop
    stop = True
signal.signal(signal.SIGTERM, handler)
signal.signal(signal.SIGINT, handler)

base_vram = int(open(f"{card}/mem_info_vram_used").read())
base_gtt = int(open(f"{card}/mem_info_gtt_used").read())
peak_vram = base_vram
peak_gtt = base_gtt
while not stop:
    try:
        v = int(open(f"{card}/mem_info_vram_used").read())
        g = int(open(f"{card}/mem_info_gtt_used").read())
        if v > peak_vram:
            peak_vram = v
        if g > peak_gtt:
            peak_gtt = g
    except Exception:
        pass
    time.sleep(0.2)

with open(out, "w") as f:
    json.dump({
        "base_vram_mib": round(base_vram / 1048576, 1),
        "peak_vram_mib": round(peak_vram / 1048576, 1),
        "delta_vram_mib": round((peak_vram - base_vram) / 1048576, 1),
        "base_gtt_mib": round(base_gtt / 1048576, 1),
        "peak_gtt_mib": round(peak_gtt / 1048576, 1),
        "delta_gtt_mib": round((peak_gtt - base_gtt) / 1048576, 1),
    }, f, indent=2)
PY
    MON_PID=$!
}

stop_vram_sampler() {
    if [ -n "${MON_PID:-}" ]; then
        kill -TERM "$MON_PID" 2>/dev/null || true
        wait "$MON_PID" 2>/dev/null || true
        MON_PID=""
    fi
}

run_server_mtp() {
    local model_path="$1"
    local model_key="$2"
    local n_draft="$3"
    local log_file="$OUT_DIR/${model_key}_mtp${n_draft}_server.log"
    local out_json="$OUT_DIR/${model_key}_mtp${n_draft}.json"
    local vram_json="$OUT_DIR/${model_key}_mtp${n_draft}_vram.json"

    ensure_gpu_idle
    start_vram_sampler "$vram_json"

    run_isolated "$BUILD_DIR/bin/llama-server" \
        -m "$model_path" \
        --host 127.0.0.1 --port "$PORT" \
        --device "$DEVICE_NAME" --split-mode none --main-gpu 0 --gpu-layers all \
        --jinja --ctx-size 16384 --predict 256 --parallel 1 \
        --threads "$THREADS" --threads-batch "$THREADS" --batch-size 512 --ubatch-size 512 \
        --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on \
        --fit off --cache-ram 0 --ctx-checkpoints 0 --no-context-shift --no-warmup \
        --load-mode none --no-op-offload --slots --kv-offload \
        --spec-type draft-mtp --spec-draft-n-max "$n_draft" \
        --reasoning-format deepseek --reasoning off \
        --chat-template-kwargs '{"enable_thinking":false}' \
        >"$log_file" 2>&1 &
    local srv_pid=$!

    stop_bg_procs() {
        if kill -0 "$srv_pid" 2>/dev/null; then
            kill -TERM "$srv_pid" 2>/dev/null || true
            for _ in $(seq 1 50); do
                kill -0 "$srv_pid" 2>/dev/null || break
                sleep 0.1
            done
            kill -KILL "$srv_pid" 2>/dev/null || true
        fi
        wait "$srv_pid" 2>/dev/null || true
        stop_vram_sampler
    }
    trap stop_bg_procs RETURN

    for _ in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$srv_pid" 2>/dev/null; then
            echo "ERROR: llama-server exited prematurely (see $log_file)" >&2
            tail -n 40 "$log_file" >&2 || true
            exit 1
        fi
        sleep 0.5
    done
    if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "ERROR: llama-server failed health check (see $log_file)" >&2
        tail -n 40 "$log_file" >&2 || true
        exit 1
    fi

    python3 - "$PORT" "$out_json" "$MODE" "$SERVER_WARMUP" <<'PYEOF'
import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
out_path = sys.argv[2]
mode = sys.argv[3]
server_warmup = sys.argv[4] == "1"
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def call_srv(messages, temp=0.0, max_tokens=256, seed=42):
    payload = {
        "model": "gfx1030-bench",
        "messages": messages,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.8,
        "top_k": 1 if temp == 0.0 else 20,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return {
        "wall_s": dt,
        "timings": data.get("timings", {}),
        "text": data["choices"][0]["message"]["content"],
    }

short_prompt = (
    "Write a self-contained HIP/CUDA C++ device function using packed int8 dot products and warp shuffles "
    "to compute a quantized dot product over a 256-element K tile, followed by a concise technical explanation "
    "of register pressure, Wave32 occupancy, and LDS bank conflicts."
)

# Keep short_greedy as the first completion by default, even in full mode.
if server_warmup:
    _ = call_srv([{"role": "user", "content": "Say ok."}], temp=0.0, max_tokens=16, seed=42)

results = []
results.append(("short_greedy", call_srv([{"role": "user", "content": short_prompt}], temp=0.0, max_tokens=256, seed=42)))
results.append(("short_temp07", call_srv([{"role": "user", "content": short_prompt}], temp=0.7, max_tokens=256, seed=42)))

if mode == "full":
    filler = (
        "Passive SIMD dot products using v_dot4_i32_i8 process four int8 multiply-accumulates per 32-bit register. "
        "Navi 21 gfx1030 provides 1024 VGPRs per SIMD32, 64 KB LDS per CU, and 128 MB Infinity Cache. "
    ) * 95
    long_prompt = filler + "\nSummarize the architectural bottleneck above and write a short C++ helper function."
    results.append(("ctx4k_greedy", call_srv([{"role": "user", "content": long_prompt}], temp=0.0, max_tokens=192, seed=42)))

out_obj = {}
for name, r in results:
    out_obj[name] = r
    t = r["timings"]
    dn = t.get("draft_n", 0)
    da = t.get("draft_n_accepted", 0)
    acc = (100.0 * da / dn) if dn else 0.0
    print(
        f"  [{name}] pp={t.get('prompt_n', 0)} ({t.get('prompt_per_second', 0):.2f} tok/s), "
        f"tg={t.get('predicted_n', 0)} ({t.get('predicted_per_second', 0):.2f} tok/s), "
        f"draft={da}/{dn} ({acc:.1f}%), wall={r['wall_s']:.2f}s"
    )

with open(out_path, "w") as f:
    json.dump(out_obj, f, indent=2)
PYEOF

    stop_bg_procs
    trap - RETURN
    if [ -f "$vram_json" ]; then
        echo "  [VRAM] $(tr -d '\n ' < "$vram_json")"
    fi
    sleep 1
}

# Write raw llama-bench JSONL to disk atomically per invocation so parser errors
# never discard completed GPU captures.
run_bench_capture() {
    local out_file="$1"
    shift
    local tmp_out
    tmp_out=$(mktemp "${out_file}.XXXXXX")
    if run_isolated "$BUILD_DIR/bin/llama-bench" "$@" > "$tmp_out"; then
        if cat "$tmp_out" >> "$out_file"; then
            rm -f "$tmp_out"
        else
            echo "ERROR: Failed to append capture to $out_file; preserving $tmp_out" >&2
            return 1
        fi
    else
        local rc=$?
        echo "ERROR: llama-bench failed (rc=$rc); preserving partial capture at $tmp_out" >&2
        if cat "$tmp_out" >> "$out_file"; then
            rm -f "$tmp_out"
        else
            echo "ERROR: Failed to append partial capture to $out_file; preserving $tmp_out" >&2
            return 1
        fi
        return "$rc"
    fi
}

for spec in $MODEL_FILTER; do
    MPATH=$(get_model_path "$spec")
    MKEY=$(get_model_slug "$spec")
    if [ ! -f "$MPATH" ]; then
        echo "ERROR: Missing model $MPATH" >&2
        exit 1
    fi

    echo "=== Running llama-bench [$BACKEND / $TAG] on $MKEY ($MODE) ==="
    ensure_gpu_idle

    BENCH_OUT="$OUT_DIR/${MKEY}_bench.jsonl"
    rm -f "$BENCH_OUT"

    # 1) d=0 q8_0/q8_0: consolidate bulk prefill (pp512), short-prompt (pp16..64), and decode (tg128) in 1 model load
    if [ "$MODE" = "full" ]; then
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg 0 -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 16,24,32,64,512 -n 128 -d 0 -ctk q8_0 -ctv q8_0 -r "$REPS" -o jsonl

        start_vram_sampler "$OUT_DIR/${MKEY}_bench_d8k16k_vram.json"
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg 0 -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 2,3,4,8 -n 128 -d 8192,16384 -ctk q8_0 -ctv q8_0 -r "$REPS" -o jsonl
        stop_vram_sampler

        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg 0 -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 512 -n 128 -d 0 -ctk q4_0 -ctv q4_0 -r "$REPS" -o jsonl

        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg 0 -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 2,3,4,8 -n 128 -d 8192,16384 -ctk q4_0 -ctv q4_0 -r "$REPS" -o jsonl
    else
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg 0 -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 16,32,64,512 -n 128 -d 0 -ctk q8_0 -ctv q8_0 -r "$REPS" -o jsonl
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg 0 -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 2,4,8 -n 128 -d 8192 -ctk q8_0 -ctv q8_0 -r "$REPS" -o jsonl
    fi

    # Non-destructive decoupled JSONL check (never modifies raw $BENCH_OUT)
    if ! python3 - "$BENCH_OUT" <<'PY'
import json, sys
p = sys.argv[1]
ok = bad = 0
for ln in open(p, errors="replace"):
    s = ln.strip()
    if not s:
        continue
    try:
        json.loads(s)
        ok += 1
    except json.JSONDecodeError:
        bad += 1
if bad or ok == 0:
    print(f"WARNING: {p} has {ok} valid / {bad} non-JSON lines (raw capture preserved).", file=sys.stderr)
    sys.exit(1)
print(f"  [JSONL] {p}: {ok} valid rows")
PY
    then
        echo "WARNING: Post-capture validation flagged $BENCH_OUT; raw capture kept intact." >&2
>>>>>>> fa41da5 (chore: add .ignore/.rgignore, parallelize audit_hip_resources, add verify_fast & check_patches, harden bench_ab)
    fi

    if should_run_mtp "$MPATH"; then
        echo "=== Running draft-mtp server bench [$BACKEND / $TAG] on $MKEY ==="
        run_server_mtp "$MPATH" "$MKEY" 2
        if [ "$MODE" = "full" ] && [ "$MKEY" != "9b_iq3xxs" ]; then
            run_server_mtp "$MPATH" "$MKEY" 3
        fi
    else
        echo "=== Skipping draft-mtp server bench [$BACKEND / $TAG] for non-MTP model $MKEY ==="
    fi
done

echo "Completed benchmark suite [$BACKEND / $TAG] -> $OUT_DIR"
echo "Parse separately: \"$ROOT/scripts/parse_results.py\" <base_tag> \"$TAG\""
