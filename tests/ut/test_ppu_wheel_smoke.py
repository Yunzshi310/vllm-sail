# SPDX-License-Identifier: Apache-2.0
"""Tests for build-artifact and runtime wheel import smoke protection."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts.ci import ppu_wheel_smoke

ROOT = Path(__file__).resolve().parents[2]

_SYNTHETIC_TOPK = """\
def flashinfer_sampler_supported() -> bool:
    if not current_platform.is_cuda():
        return False
    if not envs.VLLM_USE_FLASHINFER_SAMPLER:
        return False
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    capability = current_platform.get_device_capability()
    unsupported_reason = None
    if not has_flashinfer():
        unsupported_reason = "FlashInfer kernels are disabled"
    elif not FlashInferBackend.supports_compute_capability(capability):
        unsupported_reason = f"unsupported compute capability {capability.as_version_str()}"
    elif current_platform.num_compute_units(torch.accelerator.current_device_index()) <= 16:
        unsupported_reason = "requires > 16 SMs"
    else:
        unsupported_reason = _flashinfer_jit_unsupported_reason(capability)
    if unsupported_reason is None:
        return True
    if envs.is_set("VLLM_USE_FLASHINFER_SAMPLER"):
        raise RuntimeError(f"FlashInfer top-p/top-k sampling unavailable: {unsupported_reason}.")
    return False
"""

_ENTRY_POINTS = """\
[vllm.platform_plugins]
ppu = vllm_sail:register

[vllm.general_plugins]
ppu = vllm_sail:register_out_of_tree
"""


def _build_synthetic_vllm_wheel(
    path: Path, *, include_sampler_probe: bool = True
) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("vllm/__init__.py", "")
        zf.writestr(
            "vllm/v1/worker/gpu/sample/sampler.py",
            "from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sampler_supported\n"
            if include_sampler_probe
            else "def other(): pass\n",
        )
        zf.writestr(
            "vllm/v1/sample/ops/topk_topp_sampler.py",
            _SYNTHETIC_TOPK if include_sampler_probe else "def other(): pass\n",
        )
        zf.writestr("vllm-0.0.0.dist-info/METADATA", "Name: vllm\nVersion: 0.0.0\n")
    return path


def _build_synthetic_sail_wheel(
    path: Path,
    *,
    overrides: dict[str, str] | None = None,
    entry_points: str | None = _ENTRY_POINTS,
) -> Path:
    overrides = overrides or {}
    pkg_dir = ROOT / "vllm_sail"
    with zipfile.ZipFile(path, "w") as zf:
        for file_path in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in file_path.parts:
                continue
            arcname = file_path.relative_to(ROOT).as_posix()
            if arcname in overrides:
                continue
            zf.write(file_path, arcname)
        for arcname, text in overrides.items():
            zf.writestr(arcname, text)
        if entry_points is not None:
            zf.writestr("vllm_sail-0.0.0.dist-info/entry_points.txt", entry_points)
        zf.writestr(
            "vllm_sail-0.0.0.dist-info/METADATA", "Name: vllm-sail\nVersion: 0.0.0\n"
        )
    return path


def test_wheel_smoke_passes_for_real_checkout_sail_wheel(tmp_path: Path) -> None:
    vllm_whl = _build_synthetic_vllm_wheel(tmp_path / "vllm-0.0.0-py3-none-any.whl")
    sail_whl = _build_synthetic_sail_wheel(
        tmp_path / "vllm_sail-0.0.0-cp313-cp313-linux_x86_64.whl"
    )
    rc = ppu_wheel_smoke.run_build_smoke(
        vllm_wheel=vllm_whl, sail_wheel=sail_whl, skip_compat_check=True
    )
    assert rc == 0


def test_wheel_smoke_fails_closed_when_probe_fix_is_disabled(tmp_path: Path) -> None:
    vllm_whl = _build_synthetic_vllm_wheel(tmp_path / "vllm-0.0.0-py3-none-any.whl")
    sail_whl = _build_synthetic_sail_wheel(
        tmp_path / "vllm_sail-0.0.0-cp313-cp313-linux_x86_64.whl",
        overrides={
            "vllm_sail/patch/bugfix/flashinfer_sampler_probe.py": (
                "def install() -> None:\n    return None\n"
            )
        },
    )
    with pytest.raises(RuntimeError, match="wheel import smoke failed"):
        ppu_wheel_smoke.run_build_smoke(
            vllm_wheel=vllm_whl, sail_wheel=sail_whl, skip_compat_check=True
        )


def test_wheel_smoke_rejects_missing_bugfix_registration_and_entry_points(
    tmp_path: Path,
) -> None:
    vllm_whl = _build_synthetic_vllm_wheel(tmp_path / "vllm-0.0.0-py3-none-any.whl")
    missing_ep_whl = _build_synthetic_sail_wheel(
        tmp_path / "sail_no_ep.whl",
        entry_points="[vllm.platform_plugins]\nppu = vllm_sail:register\n",
    )
    with pytest.raises(ValueError, match="vllm.general_plugins"):
        ppu_wheel_smoke.run_build_smoke(
            vllm_wheel=vllm_whl, sail_wheel=missing_ep_whl, skip_compat_check=True
        )

    unwired_bugfix_whl = _build_synthetic_sail_wheel(
        tmp_path / "sail_unwired.whl",
        overrides={
            "vllm_sail/patch/bugfix/__init__.py": "def install() -> None:\n    pass\n"
        },
    )
    with pytest.raises(ValueError, match="flashinfer_sampler_probe.install"):
        ppu_wheel_smoke.run_build_smoke(
            vllm_wheel=vllm_whl, sail_wheel=unwired_bugfix_whl, skip_compat_check=True
        )


def test_build_and_runtime_scripts_wire_sampler_smoke_and_valid_bash() -> None:
    build_script = ROOT / "scripts/ci/build_ppu_wheels.sh"
    pin_script = ROOT / "scripts/ci/ppu_pin_ut.sh"
    smoke_script = ROOT / "scripts/ci/ppu_e2e_smoke.sh"

    build_text = build_script.read_text(encoding="utf-8")
    assert 'ppu_wheel_smoke.py" build' in build_text
    assert build_text.index('ppu_wheel_smoke.py" build') < build_text.index(
        'ppu_image_stack.py" verify'
    )

    for script in (pin_script, smoke_script):
        text = script.read_text(encoding="utf-8")
        assert "vllm_sail.register_out_of_tree()" in text
        assert "flashinfer_sampler_supported" in text
        assert (
            "v1_sampler.flashinfer_sampler_supported is flashinfer_sampler_supported"
            in text
        )

    for script in (build_script, pin_script, smoke_script):
        proc = subprocess.run(
            ["bash", "-n", str(script)], capture_output=True, text=True
        )
        assert proc.returncode == 0, f"{script}: {proc.stderr}"
