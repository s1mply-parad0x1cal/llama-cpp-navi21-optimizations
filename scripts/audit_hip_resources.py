#!/usr/bin/env python3
"""
Gate A AMDHSA Kernel Resource & Spill Auditor for gfx1030.
Extracts the .hip_fatbin section from libggml-hip.so via llvm-objcopy, parses all
concatenated __CLANG_OFFLOAD_BUNDLE__ blobs for gfx1030 code objects, runs
llvm-readobj --notes on them, demangles kernel symbols via llvm-cxxfilt, computes
RDNA2 Wave32 occupancy tiers, and flags any scratch / VGPR / SGPR spills.
"""

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

LLVM_OBJCOPY = os.environ.get("LLVM_OBJCOPY") or shutil.which("llvm-objcopy") or "/opt/rocm/lib/llvm/bin/llvm-objcopy"
LLVM_READOBJ = os.environ.get("LLVM_READOBJ") or shutil.which("llvm-readobj") or "/opt/rocm/lib/llvm/bin/llvm-readobj"
CXXFILT = os.environ.get("CXXFILT") or shutil.which("llvm-cxxfilt") or shutil.which("c++filt") or "/opt/rocm/lib/llvm/bin/llvm-cxxfilt"
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def align_up(val: int, gran: int) -> int:
    return ((val + gran - 1) // gran) * gran


def rdna2_wave32_occupancy(vgprs: int, sgprs: int, lds_bytes: int, nthreads: int) -> dict:
    # RDNA2 (gfx1030):
    # - 2 SIMD32 per CU, 1,024 VGPRs per SIMD32, Wave32 VGPR allocation granularity = 8
    # - Max 16 waves/SIMD32 (32 waves/CU), max 16 WGs/CU, max 64 KiB LDS/CU
    vgpr_alloc = max(8, align_up(max(1, vgprs), 8))
    waves_per_simd_vgpr = min(16, 1024 // vgpr_alloc)
    waves_per_wg = max(1, (nthreads + 31) // 32)
    waves_per_cu_vgpr = waves_per_simd_vgpr * 2
    if lds_bytes > 0:
        wgs_per_cu_lds = max(0, 65536 // lds_bytes)
        waves_per_cu_lds = wgs_per_cu_lds * waves_per_wg
    else:
        waves_per_cu_lds = 32
    max_waves_per_cu = min(32, waves_per_cu_vgpr, waves_per_cu_lds)
    wgs_per_cu_cap = min(16, max_waves_per_cu // waves_per_wg)
    if lds_bytes > 0:
        wgs_per_cu_cap = min(wgs_per_cu_cap, 65536 // lds_bytes)
    effective_waves_per_cu = wgs_per_cu_cap * waves_per_wg
    return {
        "vgpr_alloc": vgpr_alloc,
        "waves_per_simd_vgpr": waves_per_simd_vgpr,
        "effective_waves_per_cu": min(32, effective_waves_per_cu),
        "occupancy_pct": round(100.0 * min(32, effective_waves_per_cu) / 32.0, 1),
    }


def extract_gfx1030_hsacos(fatbin_bytes: bytes, tmpdir: str, arch_substr: str = "gfx1030") -> list:
    paths = []
    pos = 0
    idx = 0
    n = len(fatbin_bytes)
    while pos < n:
        hit = fatbin_bytes.find(BUNDLE_MAGIC, pos)
        if hit == -1:
            break
        off = hit + len(BUNDLE_MAGIC)
        if off + 8 > n:
            break
        num_entries = struct.unpack_from("<Q", fatbin_bytes, off)[0]
        off += 8
        max_end = off
        ok = True
        for _ in range(num_entries):
            if off + 24 > n:
                ok = False
                break
            e_off, e_size, t_len = struct.unpack_from("<QQQ", fatbin_bytes, off)
            off += 24
            if off + t_len > n:
                ok = False
                break
            triple = fatbin_bytes[off : off + t_len].decode("utf-8", errors="replace")
            off += t_len
            end = hit + e_off + e_size
            if end > max_end:
                max_end = end
            if arch_substr in triple and e_size > 0 and hit + e_off + e_size <= n:
                out_p = os.path.join(tmpdir, f"bundle_{idx}.hsaco")
                with open(out_p, "wb") as f:
                    f.write(fatbin_bytes[hit + e_off : hit + e_off + e_size])
                paths.append(out_p)
                idx += 1
        pos = max(max_end, hit + len(BUNDLE_MAGIC)) if ok else hit + len(BUNDLE_MAGIC)
    return paths


def parse_amdhsa_notes(notes_text: str) -> list:
    kernels = []
    for m in re.finditer(r"amdhsa\.kernels:\s*\n(.*?)(?:\n\s*amdhsa\.|\n\S|\Z)", notes_text, re.DOTALL):
        block = m.group(1)
        cur = None
        for raw_line in block.splitlines():
            line = raw_line.rstrip()
            if re.match(r"^\s*-\s+\.", line):
                if cur is not None:
                    kernels.append(cur)
                cur = {}
                line = re.sub(r"^\s*-\s+", "    ", line)
            if cur is not None:
                kv = re.match(r"^\s*(\.[a-zA-Z0-9_]+):\s*(.*)$", line)
                if kv:
                    k, v = kv.group(1), kv.group(2).strip()
                    if v.startswith("'") and v.endswith("'"):
                        v = v[1:-1]
                    elif re.fullmatch(r"-?\d+", v):
                        v = int(v)
                    cur[k] = v
        if cur is not None:
            kernels.append(cur)
    return kernels


def demangle_names(names: list) -> list:
    if not names:
        return []
    proc = subprocess.run(
        [CXXFILT],
        input="\n".join(names) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out = proc.stdout.splitlines()
    return out if len(out) == len(names) else names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_so", help="Path to libggml-hip.so")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--arch", default="gfx1030")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmpd:
        fatbin_path = os.path.join(tmpd, "hip_fatbin.bin")
        subprocess.run(
            [LLVM_OBJCOPY, "--dump-section", f".hip_fatbin={fatbin_path}", args.input_so],
            check=True,
        )
        with open(fatbin_path, "rb") as f:
            fatbin_bytes = f.read()
        hsacos = extract_gfx1030_hsacos(fatbin_bytes, tmpd, args.arch)
        if not hsacos:
            raise RuntimeError(f"No {args.arch} ELF objects extracted from .hip_fatbin in {args.input_so}")

        raw_kernels = []
        # Run llvm-readobj in batches
        for i in range(0, len(hsacos), 32):
            batch = hsacos[i : i + 32]
            res = subprocess.run(
                [LLVM_READOBJ, "--notes", *batch],
                text=True,
                capture_output=True,
                check=True,
            )
            raw_kernels.extend(parse_amdhsa_notes(res.stdout))

    mangled = [str(k.get(".name", "")) for k in raw_kernels]
    demangled = demangle_names(mangled)

    seen = set()
    records = []
    spills = []
    for k, dm in zip(raw_kernels, demangled):
        key = k.get(".name", "")
        if key in seen:
            continue
        seen.add(key)
        vgpr = int(k.get(".vgpr_count", 0))
        sgpr = int(k.get(".sgpr_count", 0))
        lds = int(k.get(".group_segment_fixed_size", 0))
        scratch = int(k.get(".private_segment_fixed_size", 0))
        vgpr_spill = int(k.get(".vgpr_spill_count", 0))
        sgpr_spill = int(k.get(".sgpr_spill_count", 0))
        wave = int(k.get(".wavefront_size", 32))
        max_flat = int(k.get(".max_flat_workgroup_size", 256))
        occ = rdna2_wave32_occupancy(vgpr, sgpr, lds, min(max_flat, 256))
        rec = {
            "mangled": key,
            "name": dm,
            "wavefront_size": wave,
            "max_flat_wg_size": max_flat,
            "vgpr": vgpr,
            "sgpr": sgpr,
            "lds_bytes": lds,
            "scratch_bytes": scratch,
            "vgpr_spill": vgpr_spill,
            "sgpr_spill": sgpr_spill,
            **occ,
        }
        records.append(rec)
        if scratch > 0 or vgpr_spill > 0 or sgpr_spill > 0:
            spills.append(rec)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(
            {
                "input": args.input_so,
                "arch": args.arch,
                "hsaco_count": len(hsacos),
                "total_kernels": len(records),
                "non_wave32_count": sum(1 for r in records if r["wavefront_size"] != 32),
                "spill_or_scratch_count": len(spills),
                "spills": spills,
                "kernels": records,
            },
            f,
            indent=2,
        )

    hot_patterns = (
        "mul_mat_vec_q",
        "mul_mat_q",
        "flash_attn",
        "dequantize",
        "rms_norm",
        "soft_max",
        "gated_delta_net",
        "ssm_conv",
        "quantize_q8_1",
        "rope",
    )
    hot = [r for r in records if any(p in r["name"] for p in hot_patterns)]
    hot.sort(key=lambda r: (-r["scratch_bytes"], -r["vgpr_spill"], -r["vgpr"], r["name"]))

    lines = [
        f"# Gate A HIP Resource Audit (`{args.arch}`)",
        "",
        f"- **Binary:** `{args.input_so}` ({len(hsacos)} bundled code objects)",
        f"- **Unique Kernels:** `{len(records)}`",
        f"- **Wavefront != 32:** `{sum(1 for r in records if r['wavefront_size'] != 32)}`",
        f"- **Kernels with Scratch > 0 or Spill > 0:** `{len(spills)}`",
        "",
    ]
    if spills:
        lines.append("## Kernels With Non-Zero Scratch or Register Spills")
        lines.append("")
        lines.append("| Kernel | Wave | VGPR | SGPR | LDS (B) | Scratch (B) | VGPR Spill | SGPR Spill |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(spills, key=lambda x: (-x["scratch_bytes"], -x["vgpr_spill"], x["name"]))[:80]:
            nm = r["name"][:110]
            lines.append(
                f"| `{nm}` | {r['wavefront_size']} | {r['vgpr']} | {r['sgpr']} | {r['lds_bytes']} | {r['scratch_bytes']} | {r['vgpr_spill']} | {r['sgpr_spill']} |"
            )
        lines.append("")

    lines.append("## Highest-VGPR Hot Inference Kernels (Top 50)")
    lines.append("")
    lines.append("| Kernel | VGPR (Alloc) | SGPR | LDS (B) | Scratch | Waves/SIMD (VGPR) | Waves/CU |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in hot[:50]:
        nm = r["name"][:110]
        lines.append(
            f"| `{nm}` | {r['vgpr']} ({r['vgpr_alloc']}) | {r['sgpr']} | {r['lds_bytes']} | {r['scratch_bytes']} | {r['waves_per_simd_vgpr']}/16 | {r['effective_waves_per_cu']}/32 ({r['occupancy_pct']}%) |"
        )

    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Audited {len(records)} kernels from {len(hsacos)} HSACOs: "
        f"non_wave32={sum(1 for r in records if r['wavefront_size'] != 32)}, "
        f"spills_or_scratch={len(spills)}"
    )


if __name__ == "__main__":
    main()
