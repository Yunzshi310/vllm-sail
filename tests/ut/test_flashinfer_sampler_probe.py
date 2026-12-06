# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the PPU FlashInfer sampler-probe ImportError fallback."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function
from vllm_sail.patch.utils import PATCH_REGISTRY, original_of, patch

MODULE_PATH = (
    Path(__file__).parents[2] / "vllm_sail/patch/bugfix/flashinfer_sampler_probe.py"
)
TARGET = "vllm.v1.sample.ops.topk_topp_sampler.flashinfer_sampler_supported"
CONSUMER_TARGET = "vllm.v1.worker.gpu.sample.sampler.flashinfer_sampler_supported"


@pytest.fixture
def probe_module():
    spec = importlib.util.spec_from_file_location("_flashinfer_probe_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    count = len(PATCH_REGISTRY)
    try:
        yield module
    finally:
        del PATCH_REGISTRY[count:]


def _install_stub_modules(
    monkeypatch,
    *,
    ppu: bool = True,
    cuda: bool = True,
    env_setting: str | None = None,
    probe_fn=None,
    preload_sampler: bool = False,
):
    warnings: list[tuple[str, tuple[object, ...]]] = []
    infos: list[tuple[str, tuple[object, ...]]] = []

    class _Envs(types.ModuleType):
        def __init__(self) -> None:
            super().__init__("vllm.envs")

        def is_set(self, name: str) -> bool:
            assert name == "VLLM_USE_FLASHINFER_SAMPLER"
            return env_setting is not None

        @property
        def VLLM_USE_FLASHINFER_SAMPLER(self) -> bool:
            if env_setting is None:
                return True
            return env_setting not in ("0", "false", "False", "")

    logger = NS(
        warning_once=lambda msg, *args, **kwargs: warnings.append((msg, args)),
        info_once=lambda msg, *args, **kwargs: infos.append((msg, args)),
    )
    envs_obj = _Envs()
    platform_obj = NS(
        is_ppu=lambda: ppu,
        is_cuda=lambda: cuda,
        get_device_capability=lambda: NS(as_version_str=lambda: "8.9"),
        num_compute_units=lambda _idx: 128,
    )
    leaves = {
        "vllm": NS(envs=envs_obj),
        "vllm.envs": envs_obj,
        "vllm.logger": NS(init_logger=lambda _name: logger),
        "vllm.platforms": NS(current_platform=platform_obj),
        "vllm.v1.sample.ops.topk_topp_sampler": NS(
            flashinfer_sampler_supported=probe_fn or (lambda: False)
        ),
    }
    if preload_sampler:
        leaves["vllm.v1.worker.gpu.sample.sampler"] = NS(
            flashinfer_sampler_supported=leaves[
                "vllm.v1.sample.ops.topk_topp_sampler"
            ].flashinfer_sampler_supported
        )

    names = set(leaves)
    for name in list(leaves):
        parts = name.split(".")
        names.update(".".join(parts[:i]) for i in range(1, len(parts)))
    for name in sorted(names, key=lambda value: value.count(".")):
        if name == "vllm.envs":
            monkeypatch.setitem(sys.modules, name, envs_obj)
            continue
        module = types.ModuleType(name)
        module.__path__ = []
        if name in leaves:
            module.__dict__.update(vars(leaves[name]))
        monkeypatch.setitem(sys.modules, name, module)
    return warnings, infos, envs_obj, logger, platform_obj


def test_bugfix_import_does_not_install_sampler_probe(monkeypatch):
    import vllm_sail.patch.bugfix as bugfix
    import vllm_sail.patch.bugfix.flashinfer_sampler_probe as probe

    def unexpected():
        pytest.fail("importing vllm_sail.patch.bugfix must not install patches")

    monkeypatch.setattr(probe, "install", unexpected)
    assert importlib.import_module("vllm_sail.patch.bugfix") is bugfix
    assert callable(bugfix.install)


@pytest.mark.parametrize(
    "exc",
    [
        ImportError(
            "cannot import name 'BatchPrefillWithCausalBidirectionalRangesWrapper' "
            "from 'flashinfer'",
            name="flashinfer",
        ),
        ModuleNotFoundError("No module named 'flashinfer'", name="flashinfer"),
        ImportError(
            "cannot import name 'x' from 'flashinfer.decode'", name="flashinfer.decode"
        ),
        ImportError(
            "undefined symbol in flashinfer extension",
            path="/opt/venv/lib/python3.12/site-packages/flashinfer/ops.so",
        ),
    ],
)
def test_ppu_legacy_flashinfer_import_error_falls_back_when_unset(
    monkeypatch, probe_module, exc
):
    warnings, _, _, _, _ = _install_stub_modules(
        monkeypatch, ppu=True, env_setting=None
    )

    def failing_upstream() -> bool:
        raise exc

    wrapped = probe_module._wrap_flashinfer_sampler_supported(failing_upstream)
    assert wrapped() is False
    assert len(warnings) == 1
    assert "falling back" in warnings[0][0]
    assert warnings[0][1] == (exc,)


def test_ppu_explicit_opt_in_raises_runtime_error_on_flashinfer_import_error(
    monkeypatch, probe_module
):
    warnings, _, _, _, _ = _install_stub_modules(monkeypatch, ppu=True, env_setting="1")
    root_exc = ImportError(
        "cannot import name 'BatchPrefillWithCausalBidirectionalRangesWrapper' "
        "from 'flashinfer'",
        name="flashinfer",
    )

    def failing_upstream() -> bool:
        raise root_exc

    wrapped = probe_module._wrap_flashinfer_sampler_supported(failing_upstream)
    with pytest.raises(
        RuntimeError, match="FlashInfer top-p/top-k sampling unavailable"
    ) as caught:
        wrapped()
    assert caught.value.__cause__ is root_exc
    assert warnings == []


def test_ppu_explicit_opt_out_returns_false_without_importing_backend(
    monkeypatch, probe_module
):
    backend_imports = []

    def upstream_like() -> bool:
        envs = sys.modules["vllm.envs"]
        if not envs.VLLM_USE_FLASHINFER_SAMPLER:
            return False
        backend_imports.append("imported")
        raise ImportError("should not reach flashinfer import", name="flashinfer")

    _install_stub_modules(
        monkeypatch, ppu=True, env_setting="0", probe_fn=upstream_like
    )
    wrapped = probe_module._wrap_flashinfer_sampler_supported(upstream_like)
    assert wrapped() is False
    assert backend_imports == []


@pytest.mark.parametrize("upstream_result", [True, False])
def test_ppu_compatible_flashinfer_preserves_upstream_path(
    monkeypatch, probe_module, upstream_result
):
    warnings, _, _, _, _ = _install_stub_modules(
        monkeypatch, ppu=True, env_setting=None
    )
    wrapped = probe_module._wrap_flashinfer_sampler_supported(lambda: upstream_result)
    assert wrapped() is upstream_result
    assert warnings == []


@pytest.mark.parametrize(
    ("ppu", "exc"),
    [
        (
            False,
            ImportError(
                "cannot import name 'BatchPrefillWithCausalBidirectionalRangesWrapper' "
                "from 'flashinfer'",
                name="flashinfer",
            ),
        ),
        (True, ImportError("No module named 'vllm.config'", name="vllm.config")),
        (True, ModuleNotFoundError("No module named 'numpy'", name="numpy")),
        (True, ImportError("unrelated internal import failure")),
    ],
)
def test_non_ppu_and_unrelated_import_errors_propagate(
    monkeypatch, probe_module, ppu, exc
):
    _install_stub_modules(monkeypatch, ppu=ppu, env_setting=None)

    def failing_upstream() -> bool:
        raise exc

    wrapped = probe_module._wrap_flashinfer_sampler_supported(failing_upstream)
    with pytest.raises(ImportError) as caught:
        wrapped()
    assert caught.value is exc


def test_install_rebinds_preloaded_sampler_consumer_and_is_idempotent(
    monkeypatch, probe_module
):
    def original() -> bool:
        raise ImportError(
            "cannot import name 'BatchPrefillWithCausalBidirectionalRangesWrapper' "
            "from 'flashinfer'",
            name="flashinfer",
        )

    _install_stub_modules(
        monkeypatch,
        ppu=True,
        env_setting=None,
        probe_fn=original,
        preload_sampler=True,
    )
    topk_mod = sys.modules["vllm.v1.sample.ops.topk_topp_sampler"]
    sampler_mod = sys.modules["vllm.v1.worker.gpu.sample.sampler"]

    before_count = len(PATCH_REGISTRY)
    probe_module.install()
    assert len(PATCH_REGISTRY) == before_count + 2
    assert (
        topk_mod.flashinfer_sampler_supported
        is sampler_mod.flashinfer_sampler_supported
    )
    assert topk_mod.flashinfer_sampler_supported() is False
    assert sampler_mod.flashinfer_sampler_supported() is False
    assert original_of(topk_mod.flashinfer_sampler_supported, TARGET) is original
    assert (
        original_of(sampler_mod.flashinfer_sampler_supported, CONSUMER_TARGET)
        is original
    )
    for record in PATCH_REGISTRY[before_count:]:
        assert record.reason.strip()
        assert record.remove_when.strip()

    # Second install() is a no-op; re-patching explicitly raises.
    probe_module.install()
    assert len(PATCH_REGISTRY) == before_count + 2
    with pytest.raises(RuntimeError, match="already patched"):
        patch(
            "vllm.v1.sample.ops.topk_topp_sampler",
            "flashinfer_sampler_supported",
            reason="test",
            remove_when="test",
        )(probe_module._wrap_flashinfer_sampler_supported(original))


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    ("env_setting", "has_wrapper", "expected"),
    [
        (None, False, False),
        ("1", False, RuntimeError),
        ("0", False, False),
        (None, True, True),
    ],
)
def test_real_upstream_flashinfer_sampler_supported_with_patch(
    monkeypatch,
    probe_module,
    upstream_source_root,
    env_setting,
    has_wrapper,
    expected,
):
    _, _, envs_obj, logger, platform_obj = _install_stub_modules(
        monkeypatch, ppu=True, env_setting=env_setting
    )
    namespace = {
        "current_platform": platform_obj,
        "envs": envs_obj,
        "logger": logger,
        "has_flashinfer": lambda: True,
        "torch": NS(accelerator=NS(current_device_index=lambda: 0)),
        "_flashinfer_jit_unsupported_reason": lambda _cap: None,
    }
    real_upstream = function(
        upstream_source_root / "vllm/v1/sample/ops/topk_topp_sampler.py",
        "flashinfer_sampler_supported",
        namespace,
    )
    topk_mod = sys.modules["vllm.v1.sample.ops.topk_topp_sampler"]
    topk_mod.flashinfer_sampler_supported = real_upstream
    sampler_mod = types.ModuleType("vllm.v1.worker.gpu.sample.sampler")
    sampler_mod.flashinfer_sampler_supported = real_upstream
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.sampler", sampler_mod)

    class _BackendModule(types.ModuleType):
        def __init__(self) -> None:
            super().__init__("vllm.v1.attention.backends.flashinfer")
            if not has_wrapper:
                raise ImportError(
                    "cannot import name "
                    "'BatchPrefillWithCausalBidirectionalRangesWrapper' from 'flashinfer'",
                    name="flashinfer",
                )

            class FlashInferBackend:
                @classmethod
                def supports_compute_capability(cls, _cap) -> bool:
                    return True

            self.FlashInferBackend = FlashInferBackend

    class _BackendFinder:
        TARGET_MOD = "vllm.v1.attention.backends.flashinfer"

        def find_spec(self, fullname, path=None, target=None):
            if fullname == self.TARGET_MOD:
                import importlib.machinery

                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            built = _BackendModule()
            module.__dict__.update(built.__dict__)

    finder = _BackendFinder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    sys.modules.pop(_BackendFinder.TARGET_MOD, None)

    probe_module.install()
    if expected is RuntimeError:
        with pytest.raises(
            RuntimeError, match="FlashInfer top-p/top-k sampling unavailable"
        ):
            sampler_mod.flashinfer_sampler_supported()
    else:
        assert sampler_mod.flashinfer_sampler_supported() is expected
