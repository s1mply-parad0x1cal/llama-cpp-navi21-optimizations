#!/usr/bin/env python3
"""CPU-only regression tests for navi21 gpu_guard.sh (PR #4 review fixes)."""
import os
import subprocess
import tempfile
from pathlib import Path

GUARD = Path(__file__).resolve().parent.parent / "scripts" / "gpu_guard.sh"


def _mk_exec(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(0o755)
    return path


def _mk_drm(root: Path, busy: str = "5", power_uw: str | None = "32000000", sclk: str | None = "S: 0Mhz *\n1: 500Mhz \n2: 2660Mhz \n") -> Path:
    drm = root / "drm"
    hwmon = drm / "hwmon" / "hwmon0"
    hwmon.mkdir(parents=True, exist_ok=True)
    (drm / "mem_info_vram_used").write_text("1000000000\n")
    (drm / "mem_info_gtt_used").write_text("50000000\n")
    (drm / "gpu_busy_percent").write_text(f"{busy}\n")
    (hwmon / "temp1_label").write_text("junction\n")
    (hwmon / "temp1_input").write_text("40000\n")
    p_file = hwmon / "power1_average"
    if power_uw is None:
        if p_file.exists():
            p_file.unlink()
    else:
        p_file.write_text(f"{power_uw}\n")
    s_file = drm / "pp_dpm_sclk"
    if sclk is None:
        if s_file.exists():
            s_file.unlink()
    else:
        s_file.write_text(sclk)
    return drm


def _run(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(GUARD)], env=env, capture_output=True, text=True)


def test_router_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        drm = _mk_drm(t)
        bdir = t / "bin"
        bdir.mkdir()
        _mk_exec(bdir / "amd-smi", "#!/usr/bin/env bash\necho 'No running processes'\n")
        base_env = {
            "PATH": f"{bdir}:{os.environ['PATH']}",
            "DRM_CARD": str(drm),
            "LLAMA_SWAP_URL": "http://127.0.0.1:18080",
            "SKIP_AMD_SMI": "1",
        }
        # Missing curl (minimal PATH without curl) -> FAIL
        no_curl_bin = t / "nocurl"
        no_curl_bin.mkdir()
        for tool in ("bash", "cat", "tr", "pgrep", "grep", "python3"):
            src = subprocess.run(["which", tool], capture_output=True, text=True).stdout.strip()
            if src:
                (no_curl_bin / tool).symlink_to(src)
        r = _run({**base_env, "PATH": str(no_curl_bin)})
        assert r.returncode != 0 and "curl is not installed" in r.stderr, r.stdout + r.stderr

        # Unreachable URL -> FAIL
        _mk_exec(bdir / "curl", "#!/usr/bin/env bash\nexit 7\n")
        r = _run(base_env)
        assert r.returncode != 0 and "Failed to query" in r.stderr, r.stdout + r.stderr

        # Empty response -> FAIL
        _mk_exec(bdir / "curl", "#!/usr/bin/env bash\nexit 0\n")
        r = _run(base_env)
        assert r.returncode != 0 and "empty response" in r.stderr, r.stdout + r.stderr

        # Invalid JSON -> FAIL
        _mk_exec(bdir / "curl", "#!/usr/bin/env bash\necho '{bad'\n")
        r = _run(base_env)
        assert r.returncode != 0 and "Invalid JSON" in r.stderr, r.stdout + r.stderr

        # Missing running list -> FAIL
        _mk_exec(bdir / "curl", "#!/usr/bin/env bash\necho '{}'\n")
        r = _run(base_env)
        assert r.returncode != 0 and "missing running list" in r.stderr, r.stdout + r.stderr

        # Active disallowed route -> FAIL
        _mk_exec(bdir / "curl", '#!/usr/bin/env bash\necho \'{"running":[{"model":"qwen-amd"}]}\'\n')
        r = _run(base_env)
        assert r.returncode != 0 and "qwen-amd" in r.stderr, r.stdout + r.stderr

        # Allowlisted route -> PASS
        r = _run({**base_env, "ALLOWED_NON_AMD_MODELS": "qwen-amd"})
        assert r.returncode == 0, r.stdout + r.stderr

        # Empty running list -> PASS
        _mk_exec(bdir / "curl", '#!/usr/bin/env bash\necho \'{"running":[]}\'\n')
        r = _run(base_env)
        assert r.returncode == 0, r.stdout + r.stderr

        # Explicitly empty LLAMA_SWAP_URL='' disables router check even without curl -> PASS
        r = _run({**base_env, "PATH": str(no_curl_bin), "LLAMA_SWAP_URL": ""})
        assert r.returncode == 0, r.stdout + r.stderr

        # Unset LLAMA_SWAP_URL defaults to http://127.0.0.1:18080 and fails closed when unreachable -> FAIL
        unset_env = {k: v for k, v in base_env.items() if k != "LLAMA_SWAP_URL"}
        _mk_exec(bdir / "curl", "#!/usr/bin/env bash\nexit 7\n")
        r = _run(unset_env)
        assert r.returncode != 0 and "127.0.0.1:18080" in r.stderr, r.stdout + r.stderr


def test_stale_gpu_busy_99_corroboration() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        bdir.mkdir()
        _mk_exec(bdir / "curl", '#!/usr/bin/env bash\necho \'{"running":[]}\'\n')
        env = {
            "PATH": f"{bdir}:{os.environ['PATH']}",
            "LLAMA_SWAP_URL": "http://127.0.0.1:18080",
            "SKIP_AMD_SMI": "1",
        }
        # (a) Stuck gpu_busy_percent=99 + idle power (32W) + idle sclk (0MHz) -> PASS with WARNING
        drm = _mk_drm(t, busy="99", power_uw="32000000", sclk="S: 0Mhz *\n1: 500Mhz \n2: 2660Mhz \n")
        r = _run({**env, "DRM_CARD": str(drm)})
        assert r.returncode == 0 and "WARNING" in r.stderr and "stale_busy_corroborated=idle" in r.stdout, r.stdout + r.stderr

        # (b) gpu_busy_percent=99 + high power (210W) -> FAIL
        drm = _mk_drm(t, busy="99", power_uw="210000000", sclk="S: 0Mhz *\n2: 2660Mhz \n")
        r = _run({**env, "DRM_CARD": str(drm)})
        assert r.returncode != 0 and "cannot corroborate" in r.stderr, r.stdout + r.stderr

        # (c) gpu_busy_percent=99 + low power + high sclk (2660MHz) -> FAIL
        drm = _mk_drm(t, busy="99", power_uw="32000000", sclk="S: 0Mhz \n2: 2660Mhz *\n")
        r = _run({**env, "DRM_CARD": str(drm)})
        assert r.returncode != 0 and "cannot corroborate" in r.stderr, r.stdout + r.stderr

        # (d) gpu_busy_percent=99 + missing secondary sensors -> FAIL
        drm = _mk_drm(t, busy="99", power_uw=None, sclk=None)
        r = _run({**env, "DRM_CARD": str(drm)})
        assert r.returncode != 0 and "cannot corroborate" in r.stderr, r.stdout + r.stderr

        # (e) Genuine partial load (gpu_busy_percent=75) even at low sensors -> FAIL
        drm = _mk_drm(t, busy="75", power_uw="32000000", sclk="S: 0Mhz *\n")
        r = _run({**env, "DRM_CARD": str(drm)})
        assert r.returncode != 0 and "75%" in r.stderr, r.stdout + r.stderr


if __name__ == "__main__":
    test_router_fail_closed()
    test_stale_gpu_busy_99_corroboration()
    print("OK: all gpu_guard regression tests passed")
