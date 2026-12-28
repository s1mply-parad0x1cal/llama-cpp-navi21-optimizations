#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <build_dir> <tu_target_or_relpath> [ops_comma_sep] [tu_obj_override]" >&2
    echo "Example: $0 build-gfx1030 ggml/src/ggml-cuda/CMakeFiles/ggml-hip.dir/__/ggml-cuda/mmvq.cu.o MUL_MAT,MUL_MAT_ID" >&2
    exit 1
fi

BUILD_DIR="$(realpath "$1")"
TU_TARGET="$2"
OPS="${3:-FLASH_ATTN_EXT,MUL_MAT,MUL_MAT_ID,RMS_NORM,SOFT_MAX,GATED_DELTA_NET,SSM_CONV}"
TU_OBJ="${4:-$BUILD_DIR/$TU_TARGET}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${ARCH:-gfx1030}"
HIP_DEV="${HIP_DEV:-0}"
DEVICE_NAME="${DEVICE_NAME:-ROCm${HIP_DEV}}"
RELINK_TARGETS="${RELINK_TARGETS:-ggml-hip test-backend-ops}"
AUDIT_OUT_DIR="${AUDIT_OUT_DIR:-$BUILD_DIR/verify_fast}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_OPS="${SKIP_OPS:-0}"

mkdir -p "$AUDIT_OUT_DIR"

if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] Stage 1/4: ninja -C '$BUILD_DIR' '$TU_TARGET'"
    echo "[dry-run] Stage 2/4: python3 '$SCRIPT_DIR/audit_hip_resources.py' --obj '$TU_OBJ' --arch '$ARCH' --out-json '$AUDIT_OUT_DIR/audit.json' --out-md '$AUDIT_OUT_DIR/audit.md'"
    if [ "$SKIP_OPS" != "1" ]; then
        echo "[dry-run] Stage 3/4: ninja -C '$BUILD_DIR' $RELINK_TARGETS"
        echo "[dry-run] Stage 4/4: HIP_VISIBLE_DEVICES='$HIP_DEV' ROCR_VISIBLE_DEVICES='$HIP_DEV' CUDA_VISIBLE_DEVICES='' '$BUILD_DIR/bin/test-backend-ops' test -b '$DEVICE_NAME' -o '$OPS'"
    fi
    exit 0
fi

echo "=== Stage 1/4: Incremental compile ($TU_TARGET) ==="
ninja -C "$BUILD_DIR" "$TU_TARGET"

echo "=== Stage 2/4: Incremental AMDHSA spill audit ($TU_OBJ) ==="
if [ ! -f "$TU_OBJ" ]; then
    echo "ERROR: Object file not found after build: $TU_OBJ (pass 4th arg tu_obj_override)." >&2
    exit 1
fi
python3 "$SCRIPT_DIR/audit_hip_resources.py" \
    --obj "$TU_OBJ" --arch "$ARCH" \
    --out-json "$AUDIT_OUT_DIR/audit.json" \
    --out-md "$AUDIT_OUT_DIR/audit.md"

python3 - "$AUDIT_OUT_DIR/audit.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if d.get("total_kernels", 0) == 0:
    print(f"ERROR: Gate A parsed 0 kernels from {d.get('input')}", file=sys.stderr)
    sys.exit(1)
if d.get("non_wave32_count", 0) > 0 or d.get("spill_or_scratch_count", 0) > 0:
    print(
        f"ERROR: Gate A failed on {d.get('input')}: "
        f"non_wave32={d.get('non_wave32_count')}, spills_or_scratch={d.get('spill_or_scratch_count')}",
        file=sys.stderr,
    )
    sys.exit(1)
PY

if [ "$SKIP_OPS" = "1" ]; then
    echo "=== Stages 3–4/4: Skipped (SKIP_OPS=1) ==="
    exit 0
fi

echo "=== Stage 3/4: Relink backend & test target ($RELINK_TARGETS) ==="
read -ra _relink_arr <<< "$RELINK_TARGETS"
ninja -C "$BUILD_DIR" "${_relink_arr[@]}"

echo "=== Stage 4/4: Single-call test-backend-ops (-o $OPS) ==="
if [ -n "${LLAMA_SWAP_URL:-}" ]; then
    running=$(curl -sf --max-time 5 "${LLAMA_SWAP_URL%/}/running" || true)
    running_compact=$(printf '%s' "$running" | tr -d ' \t\r\n')
    if [ "$running_compact" != '{"running":[]}' ]; then
        echo "ERROR: Router at ${LLAMA_SWAP_URL} is unreachable or busy: ${running}" >&2
        exit 1
    fi
fi

# Note: single comma-separated -o avoids spawning test-backend-ops N times.
# Run full link first if test-backend-ops binary is stale relative to $TU_OBJ.
HIP_VISIBLE_DEVICES="$HIP_DEV" ROCR_VISIBLE_DEVICES="$HIP_DEV" CUDA_VISIBLE_DEVICES="" \
    "$BUILD_DIR/bin/test-backend-ops" test -b "$DEVICE_NAME" -o "$OPS"
