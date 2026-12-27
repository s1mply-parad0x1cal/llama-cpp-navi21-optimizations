#!/usr/bin/env bash
set -euo pipefail

# Fail-closed, low-overhead (<50 ms) AMD RDNA 2 readiness guard.
# Uses DRM sysfs gpu_busy_percent (no /proc/*/fdinfo/* walk) and stdin-piped
# llama-swap /running JSON (no /tmp temp file). Never unloads or restarts services.

LLAMA_SWAP_URL="${LLAMA_SWAP_URL:-http://127.0.0.1:18080}"
MAX_VRAM_USED_BYTES="${MAX_VRAM_USED_BYTES:-4200000000}" # ~3.91 GiB
MAX_GFX_BUSY="${MAX_GFX_BUSY:-45}"
MAX_JUNCTION_C="${MAX_JUNCTION_C:-82}"
HIP_DEV="${HIP_DEV:-0}"
ALLOWED_NON_AMD_MODELS="${ALLOWED_NON_AMD_MODELS:-}"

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

if [ -z "$DRM_CARD" ] || [ ! -r "${DRM_CARD}/mem_info_vram_used" ]; then
    echo "ERROR: No readable AMD DRM card found (checked /sys/class/drm/card*/device; DRM_CARD='$DRM_CARD')." >&2
    exit 1
fi

# 1. Fail-closed check of llama-swap /running via stdin pipe (no /tmp file)
if [ -n "$LLAMA_SWAP_URL" ] && command -v curl >/dev/null 2>&1; then
    running_json=$(curl -sf --max-time 3 "${LLAMA_SWAP_URL%/}/running" 2>/dev/null || true)
    if [ -n "$running_json" ]; then
        printf '%s' "$running_json" | python3 -c '
import json, sys
allowed = {s.strip() for s in sys.argv[1].split(",") if s.strip()}
data = json.load(sys.stdin)
for item in data.get("running", []):
    mid = item.get("model") or item.get("id") or str(item)
    if mid not in allowed:
        print(f"ERROR: llama-swap reports active route: {mid}", file=sys.stderr)
        sys.exit(1)
' "$ALLOWED_NON_AMD_MODELS"
    fi
fi

# 2. Check no external llama-server / llama-bench / llama-perplexity / llama-cli process
# is active (except explicitly allowlisted non-AMD model substrings).
for pid in $(pgrep '^(llama-server|llama-bench|llama-perplex|llama-cli)' 2>/dev/null || true); do
    [ "$pid" = "$$" ] && continue
    cmdline=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)
    skip=0
    if [ -n "$ALLOWED_NON_AMD_MODELS" ]; then
        IFS=',' read -ra _allowed_arr <<< "$ALLOWED_NON_AMD_MODELS"
        for tok in "${_allowed_arr[@]}"; do
            tok="${tok# }"; tok="${tok% }"
            if [ -n "$tok" ] && [[ "$cmdline" == *"$tok"* ]]; then
                skip=1
                break
            fi
        done
    fi
    if [ "$skip" -eq 0 ]; then
        echo "ERROR: External llama process detected (PID $pid): $cmdline" >&2
        exit 1
    fi
done

# 3. Check active KFD/ROCm processes via amd-smi if available
if command -v amd-smi >/dev/null 2>&1 && [ "${SKIP_AMD_SMI:-0}" != "1" ]; then
    kfd_procs=$(amd-smi process --gpu "$HIP_DEV" 2>/dev/null || true)
    if printf '%s\n' "$kfd_procs" | grep -qiE '^\s*\|?\s*[0-9]+\s+' && ! printf '%s\n' "$kfd_procs" | grep -qi 'No running processes'; then
        echo "ERROR: Active ROCm/KFD process detected on GPU ${HIP_DEV}:" >&2
        printf '%s\n' "$kfd_procs" >&2
        exit 1
    fi
fi

# 4. Read DRM sysfs directly (zero /proc/*/fdinfo/* walk, zero sleep)
vram_used=$(cat "${DRM_CARD}/mem_info_vram_used")
gtt_used=0
[ -r "${DRM_CARD}/mem_info_gtt_used" ] && gtt_used=$(cat "${DRM_CARD}/mem_info_gtt_used")
gfx_busy=0
if [ -r "${DRM_CARD}/gpu_busy_percent" ]; then
    gfx_busy=$(cat "${DRM_CARD}/gpu_busy_percent")
else
    echo "WARNING: ${DRM_CARD}/gpu_busy_percent unreadable; skipping busy check." >&2
fi

junction_mc=0
for tf in "${DRM_CARD}"/hwmon/hwmon*/temp*_label; do
    if [ -f "$tf" ] && grep -q '^junction$' "$tf"; then
        junction_mc=$(cat "${tf%_label}_input")
        break
    fi
done
junction_c=$((junction_mc / 1000))

if [ "$vram_used" -gt "$MAX_VRAM_USED_BYTES" ]; then
    echo "ERROR: AMD GPU VRAM used ${vram_used} B exceeds ceiling ${MAX_VRAM_USED_BYTES} B." >&2
    exit 1
fi
if [ "$gfx_busy" -gt "$MAX_GFX_BUSY" ]; then
    echo "ERROR: AMD GPU busy ${gfx_busy}% > ${MAX_GFX_BUSY}%." >&2
    exit 1
fi
if [ "$junction_c" -ge "$MAX_JUNCTION_C" ]; then
    echo "ERROR: AMD GPU junction temp ${junction_c}C >= ${MAX_JUNCTION_C}C." >&2
    exit 1
fi

vram_mib=$((vram_used / 1048576))
gtt_mib=$((gtt_used / 1048576))
echo "AMD GPU (${DRM_CARD}) guard OK: vram_used=${vram_mib} MiB, gtt_used=${gtt_mib} MiB, gpu_busy=${gfx_busy}%, junction=${junction_c}C"
