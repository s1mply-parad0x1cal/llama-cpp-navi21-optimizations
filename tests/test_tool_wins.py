#!/usr/bin/env python3
"""CPU-only regression tests for navi21 tool-wins scripts (PR #3 review fixes)."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _mk_exec(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(0o755)
    return path


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    (repo / "f.txt").write_text("line1\nline2\nline3\n")
    subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)


def test_audit_rejects_host_only_obj() -> None:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C compiler found to build host-only test object")
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        src = t / "host.c"
        obj = t / "host.o"
        src.write_text("int host_fn(int x) { return x + 1; }\n")
        subprocess.run([cc, "-c", str(src), "-o", str(obj)], check=True)
        res = subprocess.run(
            [
                "python3",
                str(SCRIPTS / "audit_hip_resources.py"),
                "--obj",
                str(obj),
                "--out-json",
                str(t / "out.json"),
                "--out-md",
                str(t / "out.md"),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0 and "No AMDHSA kernel metadata" in res.stderr, res.stdout + res.stderr


def test_verify_fast_relinks_hip_before_ops() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        sdir = t / "scripts"
        bdir = t / "bin"
        sdir.mkdir()
        bdir.mkdir()
        shutil.copy2(SCRIPTS / "verify_fast.sh", sdir / "verify_fast.sh")
        (sdir / "verify_fast.sh").chmod(0o755)
        log = t / "calls.log"
        obj = t / "mmvq.cu.o"
        obj.write_bytes(b"")
        _mk_exec(bdir / "ninja", f'#!/usr/bin/env bash\necho ninja "$@" >> "{log}"\n')
        _mk_exec(bdir / "test-backend-ops", f'#!/usr/bin/env bash\necho ops "$@" >> "{log}"\n')
        # Stub audit_hip_resources.py returning 1 clean kernel
        (sdir / "audit_hip_resources.py").write_text(
            "import json, sys\n"
            "oj = sys.argv[sys.argv.index('--out-json')+1]\n"
            "om = sys.argv[sys.argv.index('--out-md')+1]\n"
            "json.dump({'total_kernels':1,'non_wave32_count':0,'spill_or_scratch_count':0}, open(oj,'w'))\n"
            "open(om,'w').write('# ok\\n')\n"
        )
        res = subprocess.run(
            [str(sdir / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)],
            env=dict(os.environ, PATH=f"{bdir}:{os.environ['PATH']}"),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        calls = log.read_text().splitlines()
        assert calls == [
            f"ninja -C {td} {obj.name}",
            f"ninja -C {td} ggml-hip test-backend-ops",
            "ops test -b ROCm0 -o MUL_MAT",
        ], calls


def test_check_patches_relative_dir_and_sequential_conflict() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        repo = t / "repo"
        p1 = t / "p1"
        p2 = t / "p2"
        repo.mkdir()
        p1.mkdir()
        p2.mkdir()
        _init_git_repo(repo)
        patch_a = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_A\n line3\n"
        patch_b = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_B\n line3\n"
        (p1 / "0001-a.patch").write_text(patch_a)
        (p1 / "combined-a.patch").write_text(patch_a)
        (p2 / "combined-b.patch").write_text(patch_b)

        # Relative PATCH_DIR alone must succeed
        ok = subprocess.run(
            [str(SCRIPTS / "check_patches.sh"), str(repo)],
            cwd=str(t),
            env=dict(os.environ, PATCH_DIR="p1"),
            capture_output=True,
            text=True,
        )
        assert ok.returncode == 0, ok.stdout + ok.stderr

        # Conflicting second patch must fail sequential composition
        bad = subprocess.run(
            [str(SCRIPTS / "check_patches.sh"), str(repo), "--with", "p2"],
            cwd=str(t),
            env=dict(os.environ, PATCH_DIR="p1"),
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0 and "Sequential apply failed" in bad.stderr, bad.stdout + bad.stderr
        assert (repo / "f.txt").read_text() == "line1\nline2\nline3\n"


def test_check_patches_dependent_series_and_first_patch_failure() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        repo = t / "repo"
        pdir = t / "series"
        repo.mkdir()
        pdir.mkdir()
        _init_git_repo(repo)
        # Dependent 2-patch series: 0002 edits line introduced by 0001.
        (pdir / "0001-step1.patch").write_text(
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_step1\n line3\n"
        )
        (pdir / "0002-step2.patch").write_text(
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2_step1\n+line2_step2\n line3\n"
        )
        (pdir / "combined-dep.patch").write_text(
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_step2\n line3\n"
        )
        ok = subprocess.run(
            [str(SCRIPTS / "check_patches.sh"), str(repo)],
            env=dict(os.environ, PATCH_DIR=str(pdir)),
            capture_output=True,
            text=True,
        )
        assert ok.returncode == 0, ok.stdout + ok.stderr

        # Broken 0001 followed by valid 0002 must fail (must not mask 0001 error!)
        bad_a = t / "bad_a.patch"
        good_b = t / "good_b.patch"
        bad_a.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-NO_MATCH\n+X\n line3\n")
        good_b.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_B\n line3\n")
        cp_text = (SCRIPTS / "check_patches.sh").read_text()
        start = cp_text.index("check_sequential_list() {")
        end = cp_text.index("\necho \"Checking patch series", start)
        fn_src = cp_text[start:end]
        runner = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f'TARGET_REPO="{repo}"\n'
            f"{fn_src}\n"
            f'check_sequential_list "bad_a -> good_b" "{bad_a}" "{good_b}"\n'
        )
        res = subprocess.run(["bash", "-c", runner], capture_output=True, text=True)
        assert res.returncode != 0 and "Sequential apply failed" in res.stderr, res.stdout + res.stderr
        assert (repo / "f.txt").read_text() == "line1\nline2\nline3\n"


def test_bench_ab_preserves_tmp_on_append_failure() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        outd = t / "out"
        bdir.mkdir()
        outd.mkdir()
        model = t / "mock.gguf"
        model.write_bytes(b"")
        _mk_exec(
            bdir / "llama-bench",
            '#!/usr/bin/env bash\necho \'{"type_k":"q8_0","avg_ts":42.0}\'\n',
        )
        # Extract and invoke run_bench_capture directly with a directory as out_file
        # so `>> "$out_file"` deterministically fails and must preserve `$tmp_out`.
        bench_text = (SCRIPTS / "bench_ab.sh").read_text()
        start = bench_text.index("run_bench_capture() {")
        end = bench_text.index("\nfor spec in", start)
        fn_src = bench_text[start:end]
        target_dir_as_file = outd / "cant_append.jsonl"
        target_dir_as_file.mkdir()
        runner = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f'BUILD_DIR="{t}"\n'
            'run_isolated() { "$@"; }\n'
            f"{fn_src}\n"
            f'run_bench_capture "{target_dir_as_file}"\n'
        )
        p = subprocess.run(["bash", "-c", runner], capture_output=True, text=True)
        assert p.returncode != 0 and "preserving" in p.stderr, p.stdout + p.stderr
        leftovers = list(outd.glob("cant_append.jsonl.*"))
        assert len(leftovers) == 1, leftovers
        assert '"avg_ts":42.0' in leftovers[0].read_text(), leftovers[0].read_text()


def test_audit_validates_direct_amdgpu_obj_arch() -> None:
    llvm_mc = shutil.which("llvm-mc")
    if not llvm_mc:
        raise RuntimeError("llvm-mc not found for AMDGPU direct object arch test")
    asm = (
        '.text\n'
        '.globl test_kern\n'
        '.p2align 8\n'
        '.type test_kern,@function\n'
        'test_kern:\n'
        '  s_endpgm\n'
        '.amdgpu_metadata\n'
        '---\n'
        'amdhsa.version:\n'
        '  - 1\n'
        '  - 2\n'
        'amdhsa.target: amdgcn-amd-amdhsa--{arch}\n'
        'amdhsa.kernels:\n'
        '  - .name: test_kern\n'
        '    .symbol: test_kern.kd\n'
        '    .kernarg_segment_size: 0\n'
        '    .group_segment_fixed_size: 0\n'
        '    .private_segment_fixed_size: 0\n'
        '    .kernarg_segment_align: 4\n'
        '    .wavefront_size: 32\n'
        '    .sgpr_count: 8\n'
        '    .vgpr_count: 8\n'
        '    .max_flat_workgroup_size: 256\n'
        '    .vgpr_spill_count: 0\n'
        '    .sgpr_spill_count: 0\n'
        '...\n'
        '.end_amdgpu_metadata\n'
    )
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for arch in ("gfx1100", "gfx1030"):
            s = t / f"{arch}.s"
            o = t / f"{arch}.o"
            s.write_text(asm.format(arch=arch))
            subprocess.run(
                [llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj", str(s), "-o", str(o)],
                check=True,
            )
        bad = subprocess.run(
            [
                "python3",
                str(SCRIPTS / "audit_hip_resources.py"),
                "--obj",
                str(t / "gfx1100.o"),
                "--arch",
                "gfx1030",
                "--out-json",
                str(t / "bad.json"),
                "--out-md",
                str(t / "bad.md"),
            ],
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0 and "architecture mismatch" in bad.stderr, bad.stdout + bad.stderr
        ok = subprocess.run(
            [
                "python3",
                str(SCRIPTS / "audit_hip_resources.py"),
                "--obj",
                str(t / "gfx1030.o"),
                "--arch",
                "gfx1030",
                "--out-json",
                str(t / "ok.json"),
                "--out-md",
                str(t / "ok.md"),
            ],
            capture_output=True,
            text=True,
        )
        assert ok.returncode == 0 and "Audited 1 kernels" in ok.stdout, ok.stdout + ok.stderr


def _make_offload_bundle(hsaco_bytes: bytes, arch: str) -> bytes:
    import struct
    triple = f"hipv4-amdgcn-amd-amdhsa--{arch}".encode("utf-8")
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    # header: magic + num_entries(u64) + entry(offset u64, size u64, triple_len u64) + triple
    header_size = len(magic) + 8 + 24 + len(triple)
    return (
        magic
        + struct.pack("<Q", 1)
        + struct.pack("<QQQ", header_size, len(hsaco_bytes), len(triple))
        + triple
        + hsaco_bytes
    )


def test_audit_rejects_mixed_obj_with_wrong_arch_fatbin() -> None:
    llvm_mc = shutil.which("llvm-mc")
    llvm_objcopy = shutil.which("llvm-objcopy")
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not (llvm_mc and llvm_objcopy and cc):
        raise RuntimeError("llvm-mc/llvm-objcopy/cc required for mixed fatbin test")
    asm = (
        '.text\n.globl test_kern\n.p2align 8\n.type test_kern,@function\n'
        'test_kern:\n  s_endpgm\n.amdgpu_metadata\n---\n'
        'amdhsa.version:\n  - 1\n  - 2\n'
        'amdhsa.target: amdgcn-amd-amdhsa--{arch}\n'
        'amdhsa.kernels:\n  - .name: test_kern\n    .symbol: test_kern.kd\n'
        '    .kernarg_segment_size: 0\n    .group_segment_fixed_size: 0\n'
        '    .private_segment_fixed_size: 0\n    .kernarg_segment_align: 4\n'
        '    .wavefront_size: 32\n    .sgpr_count: 8\n    .vgpr_count: 8\n'
        '    .max_flat_workgroup_size: 256\n    .vgpr_spill_count: 0\n'
        '    .sgpr_spill_count: 0\n...\n.end_amdgpu_metadata\n'
    )
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        stub_c = t / "stub.c"
        stub_c.write_text("int stub(void) { return 0; }\n")
        wrapped = {}
        for arch in ("gfx1030", "gfx1100"):
            s = t / f"{arch}.s"
            hsaco = t / f"{arch}.hsaco"
            fb = t / f"{arch}.fb"
            obj = t / f"{arch}_fat.o"
            s.write_text(asm.format(arch=arch))
            subprocess.run(
                [llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj", str(s), "-o", str(hsaco)],
                check=True,
            )
            fb.write_bytes(_make_offload_bundle(hsaco.read_bytes(), arch))
            subprocess.run([cc, "-c", str(stub_c), "-o", str(obj)], check=True)
            subprocess.run([llvm_objcopy, "--add-section", f".hip_fatbin={fb}", str(obj)], check=True)
            wrapped[arch] = obj
        bad = subprocess.run(
            [
                "python3",
                str(SCRIPTS / "audit_hip_resources.py"),
                "--obj",
                str(wrapped["gfx1030"]),
                "--obj",
                str(wrapped["gfx1100"]),
                "--arch",
                "gfx1030",
                "--out-json",
                str(t / "mix.json"),
                "--out-md",
                str(t / "mix.md"),
            ],
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0 and "gfx1100_fat.o" in bad.stderr, bad.stdout + bad.stderr


def test_check_patches_subdir_detects_fileset_mismatch() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        repo = t / "repo"
        pdir = t / "patches"
        sub = t / "scripts"
        repo.mkdir()
        pdir.mkdir()
        sub.mkdir()
        _init_git_repo(repo)
        (repo / "g.txt").write_text("g1\ng2\ng3\n")
        subprocess.run(["git", "-C", str(repo), "add", "g.txt"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add g"], check=True)
        (pdir / "0001-f.patch").write_text(
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_F\n line3\n"
        )
        (pdir / "combined-g.patch").write_text(
            "--- a/g.txt\n+++ b/g.txt\n@@ -1,3 +1,3 @@\n g1\n-g2\n+g2_G\n g3\n"
        )
        res = subprocess.run(
            [str(SCRIPTS / "check_patches.sh"), str(repo)],
            cwd=str(sub),
            env=dict(os.environ, PATCH_DIR=str(pdir)),
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0 and "File list mismatch" in res.stderr, res.stdout + res.stderr


if __name__ == "__main__":
    test_audit_rejects_host_only_obj()
    test_audit_validates_direct_amdgpu_obj_arch()
    test_audit_rejects_mixed_obj_with_wrong_arch_fatbin()
    test_verify_fast_relinks_hip_before_ops()
    test_check_patches_relative_dir_and_sequential_conflict()
    test_check_patches_dependent_series_and_first_patch_failure()
    test_check_patches_subdir_detects_fileset_mismatch()
    test_bench_ab_preserves_tmp_on_append_failure()
    print("OK: all navi21 tool-wins regression tests passed")
