#!/usr/bin/env python3
"""
Gate A AMDHSA Kernel Resource & Spill Auditor for gfx1030.
Extracts the .hip_fatbin section from libggml-hip.so via llvm-objcopy, parses all
concatenated __CLANG_OFFLOAD_BUNDLE__ blobs for gfx1030 code objects, runs
llvm-readobj --notes on them, demangles kernel symbols via llvm-cxxfilt, computes
RDNA2 Wave32 occupancy tiers, and flags any scratch / VGPR / SGPR spills.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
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


def _validate_direct_amdgpu_arch(obj_path: str, arch: str) -> None:
    res = subprocess.run(
        [LLVM_READOBJ, "--file-headers", "--notes", obj_path],
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"llvm-readobj failed on direct object {obj_path}: {res.stderr.strip()}")
    if "EM_AMDGPU" not in res.stdout:
        raise RuntimeError(f"No AMDHSA kernel metadata found in {obj_path} (not an EM_AMDGPU object)")
    arch_l = arch.lower()
    arch_u = arch.upper()
    mach_flags = [m.lower() for m in re.findall(r"EF_AMDGPU_MACH_AMDGCN_([A-Z0-9_]+)", res.stdout)]
    note_targets = re.findall(r"amdhsa\.target:\s*(\S+)", res.stdout)
    flag_ok = arch_l in mach_flags
    note_re = re.compile(rf"(?:^|[-_]){re.escape(arch_l)}(?:$|[-_])", re.IGNORECASE)
    note_ok = any(note_re.search(t) for t in note_targets)
    if not flag_ok and not note_ok:
        found = []
        if mach_flags:
            found.append("flags=" + ",".join(mach_flags))
        if note_targets:
            found.append("targets=" + ",".join(note_targets))
        detail = "; ".join(found) if found else "no architecture metadata"
        raise RuntimeError(
            f"Direct AMDGPU object {obj_path} architecture mismatch: expected '{arch}' ({arch_u}), found {detail}"
        )


def _read_hsaco_batch(batch: list) -> list:
    res = subprocess.run(
        [LLVM_READOBJ, "--notes", *batch],
        text=True,
        capture_output=True,
        check=True,
    )
    return parse_amdhsa_notes(res.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_so", nargs="?", help="Path to libggml-hip.so or .o file")
    ap.add_argument("--obj", action="append", default=[], help="Incremental object file(s) (.o) to audit instead of full .so")
    ap.add_argument("--filter", default="", help="Optional regex pre-filter on mangled kernel names before llvm-cxxfilt")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel llvm-readobj worker count")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--arch", default="gfx1030")
    args = ap.parse_args()

    targets = list(args.obj)
    if args.input_so:
        targets.insert(0, args.input_so)
    if not targets:
        ap.error("Provide input_so or at least one --obj <file.o>")
    input_label = targets[0] if len(targets) == 1 else f"{len(targets)} objects ({targets[0]}, ...)"
    filter_re = re.compile(args.filter) if args.filter else None

    with tempfile.TemporaryDirectory() as tmpd:
        hsacos = []
        direct_objs = []
        for t_idx, target in enumerate(targets):
            fatbin_path = os.path.join(tmpd, f"hip_fatbin_{t_idx}.bin")
            proc = subprocess.run(
                [LLVM_OBJCOPY, "--dump-section", f".hip_fatbin={fatbin_path}", target],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and os.path.exists(fatbin_path) and os.path.getsize(fatbin_path) > 0:
                with open(fatbin_path, "rb") as f:
                    fatbin_bytes = f.read()
                t_dir = os.path.join(tmpd, f"t{t_idx}")
                os.makedirs(t_dir, exist_ok=True)
                extracted = extract_gfx1030_hsacos(fatbin_bytes, t_dir, args.arch)
                if not extracted:
                    raise RuntimeError(f"No {args.arch} ELF objects extracted from .hip_fatbin in {target}")
                hsacos.extend(extracted)
            elif args.obj and target.endswith(".o"):
                _validate_direct_amdgpu_arch(target, args.arch)
                direct_objs.append(target)
            elif proc.returncode != 0:
                raise RuntimeError(f"llvm-objcopy failed on {target}: {proc.stderr.strip()}")
        if not hsacos and not direct_objs:
            raise RuntimeError(f"No {args.arch} ELF objects extracted from .hip_fatbin in {input_label}")

        scan_files = hsacos + direct_objs
        batch_size = max(1, min(32, (len(scan_files) + max(1, args.jobs) - 1) // max(1, args.jobs)))
        batches = [scan_files[i : i + batch_size] for i in range(0, len(scan_files), batch_size)]
        raw_kernels = []
        max_workers = max(1, min(args.jobs, len(batches)))
        if max_workers == 1:
            for batch in batches:
                raw_kernels.extend(_read_hsaco_batch(batch))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for parsed in pool.map(_read_hsaco_batch, batches):
                    raw_kernels.extend(parsed)

    if filter_re is not None:
        raw_kernels = [k for k in raw_kernels if filter_re.search(str(k.get(".name", "")))]
    if not raw_kernels:
        if filter_re is not None:
            raise RuntimeError(f"No AMDHSA kernels matched --filter '{args.filter}' in {input_label}")
        raise RuntimeError(f"No AMDHSA kernel metadata found in {input_label} (missing .hip_fatbin or amdhsa.kernels notes)")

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

    out_json_dir = os.path.dirname(args.out_json)
    if out_json_dir:
        os.makedirs(out_json_dir, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(
            {
                "input": input_label,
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
        f"- **Binary:** `{input_label}` ({len(hsacos)} bundled code objects)",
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

    out_md_dir = os.path.dirname(args.out_md)
    if out_md_dir:
        os.makedirs(out_md_dir, exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Audited {len(records)} kernels from {len(hsacos)} HSACOs: "
        f"non_wave32={sum(1 for r in records if r['wavefront_size'] != 32)}, "
        f"spills_or_scratch={len(spills)}"
    )


if __name__ == "__main__":
    main()
