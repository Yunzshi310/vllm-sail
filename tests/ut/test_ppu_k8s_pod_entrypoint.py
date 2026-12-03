# SPDX-License-Identifier: Apache-2.0
import os
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = ROOT / "scripts" / "ci" / "ppu_k8s_pod_entrypoint.sh"
VLLM_SHA = "1" * 40
SAIL_SHA = "2" * 40
CANDIDATE_SHA = "3" * 40


def _write_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _setup_staged_workspace(tmp_path: Path, mode: str) -> tuple[Path, Path, Path]:
    staged = tmp_path / "staged"
    container_root = tmp_path / "container_root"
    exchange = tmp_path / "exchange"
    exchange.mkdir()

    src = staged / ".ppu-test-source-100-1"
    (src / ".github").mkdir(parents=True)
    (src / ".github" / "vllm-main-verified.commit").write_text(
        VLLM_SHA + "\n", encoding="utf-8"
    )
    (src / "scripts" / "ci").mkdir(parents=True)

    wheels = staged / ".ppu-test-wheels-100-1"
    wheels.mkdir(parents=True)
    (wheels / "wheel-manifest.json").write_text("{}\n", encoding="utf-8")

    upstream = staged / ".ppu-test-upstream-100-1"
    if mode in ("pin-ut", "upstream-reuse"):
        (upstream / "vllm").mkdir(parents=True)
        (upstream / "vllm" / "__init__.py").write_text("", encoding="utf-8")

    return staged, container_root, exchange


def test_k8s_pod_entrypoint_bash_syntax():
    assert ENTRYPOINT.is_file()
    res = subprocess.run(
        ["bash", "-n", str(ENTRYPOINT)], capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "mode,inner_script,extra_env",
    [
        (
            "pin-ut",
            "ppu_pin_ut.sh",
            {
                "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
                "PPU_CI_EXPECTED_VLLM_COMMIT": CANDIDATE_SHA,
                "PPU_CI_CANDIDATE_UPSTREAM_COMMIT": CANDIDATE_SHA,
            },
        ),
        (
            "upstream-reuse",
            "ppu_upstream_reuse.sh",
            {
                "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
            },
        ),
        (
            "recipe-sanity",
            "ppu_e2e_recipe_sanity.sh",
            {
                "MODEL_ID": "zai-org/GLM-5",
                "RECIPE_PATH": "tests/ppu/recipes/glm-5.3.yaml",
                "POLICY_PATH": "tests/ppu/policy/models/glm-5.3.yaml",
                "TIER": "fast_sanity",
                "PPU_CI_QUEUE_S": "12",
            },
        ),
        (
            "model-test",
            "ppu_e2e_smoke.sh",
            {
                "MODEL_ID": "Qwen/Qwen3-30B-A3B",
                "SERVED_NAME": "qwen3",
                "TP_SIZE": "1",
            },
        ),
    ],
)
def test_k8s_pod_entrypoint_dispatches_modes_preserves_cvd_and_packs_artifacts(
    tmp_path, mode, inner_script, extra_env
):
    staged, container_root, exchange = _setup_staged_workspace(tmp_path, mode)
    src = staged / ".ppu-test-source-100-1"

    hf_home = tmp_path / "hf_cache"
    (hf_home / "hub").mkdir(parents=True)
    ckpt_root = tmp_path / "checkpoints"
    ckpt_root.mkdir()
    dg_cache = tmp_path / "dg_cache"
    dg_cache.mkdir()

    _write_exec(
        src / "scripts" / "ci" / inner_script,
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'test "${CUDA_VISIBLE_DEVICES:-}" = "3"\n'
        'test "${REQUIRE_PR_ARTIFACT:-}" = "true"\n'
        'test "${PPU_CI_SKIP_WHEEL_INSTALL:-}" = "false"\n'
        'test "${VLLM_USE_RUST_FRONTEND:-}" = "0"\n'
        'test "${VLLM_USE_RUST_BENCH:-}" = "0"\n'
        'out_dir="${UT_RESULTS_DIR:-${REUSE_RESULTS_DIR:-${RESULTS_DIR:-$(dirname "${SERVE_LOG}")}}}"\n'
        'mkdir -p "${out_dir}"\n'
        f'printf "mode={mode} cvd=%s vllm=%s sail=%s\\n" '
        '"$CUDA_VISIBLE_DEVICES" "$EXPECTED_VLLM_COMMIT" "$EXPECTED_SAIL_COMMIT" '
        '> "${out_dir}/probe.txt"\n',
    )

    env = {
        **os.environ,
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_ALLOW_LOCAL_EXCHANGE": "1",
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_EXCHANGE_DIR": str(exchange),
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "true",
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_HOME": str(hf_home),
        "PPU_CI_HF_HOME": str(hf_home),
        "PPU_CI_REUSE_CHECKPOINT_ROOT": str(ckpt_root),
        "PPU_CI_DG_CACHE_DIR": str(dg_cache),
        **extra_env,
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), mode], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr

    tarball = exchange / "artifacts.tar.gz"
    assert tarball.is_file()
    unpack = tmp_path / "unpacked"
    unpack.mkdir()
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(unpack)
    expected_probe = (
        unpack / "reuse" / "probe.txt"
        if mode == "upstream-reuse"
        else unpack / "probe.txt"
    )
    assert expected_probe.is_file()
    expected_vllm = extra_env.get("PPU_CI_EXPECTED_VLLM_COMMIT", VLLM_SHA)
    assert (
        expected_probe.read_text(encoding="utf-8").strip()
        == f"mode={mode} cvd=3 vllm={expected_vllm} sail={SAIL_SHA}"
    )


def test_k8s_pod_entrypoint_packs_partial_artifacts_on_failure(tmp_path):
    staged, container_root, exchange = _setup_staged_workspace(tmp_path, "pin-ut")
    src = staged / ".ppu-test-source-100-1"
    _write_exec(
        src / "scripts" / "ci" / "ppu_pin_ut.sh",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'echo "partial-log" > "${UT_RESULTS_DIR}/pin-ut.log"\n'
        "exit 17\n",
    )
    env = {
        **os.environ,
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_ALLOW_LOCAL_EXCHANGE": "1",
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_EXCHANGE_DIR": str(exchange),
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), "pin-ut"], env=env, capture_output=True, text=True
    )
    assert res.returncode == 17
    tarball = exchange / "artifacts.tar.gz"
    assert tarball.is_file()
    with tarfile.open(tarball, "r:gz") as tf:
        assert "./pin-ut.log" in tf.getnames()


@pytest.mark.parametrize(
    "mode,overrides,expected_err",
    [
        ("unknown", {}, "Unknown K8s pod runtime mode"),
        ("pin-ut", {"SAIL_K8S_SOURCE_REL": "../escape"}, "Invalid SAIL_K8S_SOURCE_REL"),
        ("pin-ut", {"PPU_CI_DEVICE_COUNT": "0"}, "PPU_CI_DEVICE_COUNT must be between"),
        (
            "upstream-reuse",
            {"PPU_CI_DEVICE_COUNT": "2"},
            "upstream-reuse requires exactly one M890 device",
        ),
        (
            "pin-ut",
            {
                "SAIL_K8S_ALLOW_LOCAL_EXCHANGE": "0",
                "SAIL_K8S_ART_EXCHANGE_DIR": "/tmp/bad",
            },
            "run-scoped NAS exchange directory",
        ),
    ],
)
def test_k8s_pod_entrypoint_rejects_invalid_inputs(
    tmp_path, mode, overrides, expected_err
):
    staged, container_root, exchange = _setup_staged_workspace(tmp_path, "pin-ut")
    env = {
        **os.environ,
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_ALLOW_LOCAL_EXCHANGE": "1",
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_EXCHANGE_DIR": str(exchange),
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        **overrides,
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), mode], env=env, capture_output=True, text=True
    )
    assert res.returncode != 0
    assert expected_err in res.stderr
